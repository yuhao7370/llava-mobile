import { restoreState, type ChatState, type Conversation, type ImageAttachment, type Message } from './chat';

type Header = { format: 2; revision: number; activeId: string | null; preferences: ChatState['preferences']; sessionIds: string[] };
type SessionRecord = Omit<Conversation, 'messages' | 'attachment'> & { messageIds: string[]; attachmentKey: string | null };
type MessageRecord = Omit<Message, 'image'> & { sessionId: string; imageKey?: string };
type ImageRecord = { key: string; image: ImageAttachment };
const stores = ['state', 'sessions', 'messages', 'images'];
let connection: Promise<IDBDatabase> | undefined;
let savedSnapshot: ChatState | null = null;
let savedRevision = 0;
let savedImages = new Set<string>();
const imageKeys = new WeakMap<ImageAttachment, string>();
let writes: Promise<void> = Promise.resolve();

export class StorageUpgradeBlocked extends Error {
  constructor(message = '本地历史正被旧版窗口占用。请关闭旧窗口后刷新，已有记录会保留。') { super(message); this.name = 'StorageUpgradeBlocked'; }
}

function database() {
  return connection ??= new Promise<IDBDatabase>((resolve, reject) => {
    let rejected = false;
    const request = indexedDB.open('llava-chat', 2);
    // A request queued behind a previous blocked upgrade may receive neither
    // success nor blocked until the older connection closes. Do not stall UI.
    const timeout = setTimeout(() => {
      rejected = true; connection = undefined;
      reject(new StorageUpgradeBlocked('本地历史暂时未能打开。如有旧版窗口，请关闭后刷新，已有记录会保留。'));
    }, 4000);
    request.onupgradeneeded = () => {
      for (const name of stores) if (!request.result.objectStoreNames.contains(name)) request.result.createObjectStore(name);
    };
    request.onsuccess = () => {
      clearTimeout(timeout);
      const db = request.result;
      if (rejected) { db.close(); return; }
      db.onversionchange = () => { db.close(); connection = undefined; savedSnapshot = null; };
      resolve(db);
    };
    request.onerror = () => { clearTimeout(timeout); rejected = true; connection = undefined; reject(request.error); };
    request.onblocked = () => { clearTimeout(timeout); rejected = true; connection = undefined; reject(new StorageUpgradeBlocked()); };
  });
}
function result<T>(request: IDBRequest<T>) {
  return new Promise<T>((resolve, reject) => { request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error); });
}

export async function loadState(): Promise<ChatState | null> {
  await writes;
  const db = await database();
  const tx = db.transaction(stores, 'readonly');
  // One transaction gives a consistent header, records and image set.
  const [raw, sessions, messages, pictures] = await Promise.all([
    result(tx.objectStore('state').get('current')),
    result<SessionRecord[]>(tx.objectStore('sessions').getAll()),
    result<MessageRecord[]>(tx.objectStore('messages').getAll()),
    result<ImageRecord[]>(tx.objectStore('images').getAll()),
  ]);
  if (raw === undefined) { savedSnapshot = null; savedRevision = 0; savedImages = new Set(); return null; }
  if (raw.format !== 2) {
    // The first successful save migrates atomically. A quota failure leaves
    // this entire legacy snapshot readable, without a duplicate backup copy.
    const legacy = restoreState(raw);
    savedSnapshot = null; savedRevision = 0; savedImages = new Set();
    return legacy;
  }
  const header = raw as Header;
  if (!Number.isSafeInteger(header.revision) || header.revision < 1 || !Array.isArray(header.sessionIds)
      || header.sessionIds.some(id => typeof id !== 'string') || new Set(header.sessionIds).size !== header.sessionIds.length) throw new Error('本地记录索引损坏');
  const imageMap = new Map(pictures.map(row => [row.key, row.image]));
  const sessionMap = new Map(sessions.map(row => [row.id, row]));
  const messageMap = new Map<string, Map<string, MessageRecord>>();
  for (const row of messages) {
    if (!messageMap.has(row.sessionId)) messageMap.set(row.sessionId, new Map());
    messageMap.get(row.sessionId)!.set(row.id, row);
  }
  const picture = (key: string): ImageAttachment => {
    const image = imageMap.get(key);
    if (!image) throw new Error('本地图片记录缺失');
    imageKeys.set(image, key);
    return image;
  };
  const hydrated: ChatState = { schema: 1, activeId: header.activeId, preferences: header.preferences, pending: null,
    sessions: header.sessionIds.map(id => {
      const record = sessionMap.get(id);
      if (!record || !Array.isArray(record.messageIds) || record.messageIds.some(key => typeof key !== 'string')
          || new Set(record.messageIds).size !== record.messageIds.length) throw new Error('本地会话记录缺失或损坏');
      const { messageIds, attachmentKey, ...session } = record;
      return { ...session, attachment: attachmentKey ? picture(attachmentKey) : null,
        messages: messageIds.map(messageId => {
          const row = messageMap.get(id)?.get(messageId);
          if (!row) throw new Error('本地消息记录缺失');
          const { sessionId: _sessionId, imageKey, ...message } = row;
          return { ...message, ...(imageKey ? { image: picture(imageKey) } : {}) };
        }) };
    }) };
  const restored = restoreState(hydrated);
  // Keep pre-normalization references so interrupted messages get their
  // streaming -> stopped change saved, while complete messages remain shared.
  savedSnapshot = hydrated; savedRevision = header.revision; savedImages = new Set(imageMap.keys());
  return restored;
}

function sameMetadata(a: Conversation | undefined, b: Conversation) {
  return a && a.title === b.title && a.titlePinned === b.titlePinned && a.createdAt === b.createdAt && a.updatedAt === b.updatedAt
    && a.draft === b.draft && a.attachment === b.attachment && a.messages.length === b.messages.length
    && a.messages.every((m, i) => m.id === b.messages[i].id);
}

async function persist(state: ChatState): Promise<void> {
  if (state === savedSnapshot) return;
  const db = await database();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(stores, 'readwrite');
    const meta = tx.objectStore('state'), sessions = tx.objectStore('sessions'), messages = tx.objectStore('messages'), images = tx.objectStore('images');
    let revision = 0;
    const liveImages = new Map<string, ImageAttachment>();
    const pictureKey = (image: ImageAttachment): string => {
      let key = imageKeys.get(image);
      if (!key) { key = crypto.randomUUID(); imageKeys.set(image, key); }
      liveImages.set(key, image); return key;
    };
    const current = meta.get('current');
    current.onsuccess = () => {
      try {
        const stored = current.result;
        if (stored && stored.format !== 2 && stored.schema !== 1) throw new Error('无法覆盖未知格式的本地记录');
        const onDiskRevision = stored?.format === 2 ? stored.revision : 0;
        if (!Number.isSafeInteger(onDiskRevision) || onDiskRevision < 0) throw new Error('本地记录版本损坏');
        // Another window may have changed/deleted records since our last save.
        // Fall back to an atomic full snapshot, preserving the existing
        // last-writer-wins semantics instead of creating dangling references.
        const replace = !savedSnapshot || stored?.format !== 2 || onDiskRevision !== savedRevision;
        if (replace) { sessions.clear(); messages.clear(); images.clear(); }
        const previous = new Map((replace ? [] : savedSnapshot!.sessions).map(s => [s.id, s]));
        for (const session of state.sessions) {
          const old = previous.get(session.id); previous.delete(session.id);
          if (session.attachment) pictureKey(session.attachment);
          for (const message of session.messages) if (message.image) pictureKey(message.image);
          if (old === session) continue;
          const oldMessages = new Map(old?.messages.map(m => [m.id, m]) ?? []);
          for (const message of session.messages) {
            if (oldMessages.get(message.id) !== message) {
              const { image, ...value } = message;
              messages.put({ ...value, sessionId: session.id, ...(image ? { imageKey: pictureKey(image) } : {}) } satisfies MessageRecord, [session.id, message.id]);
            }
            oldMessages.delete(message.id);
          }
          for (const id of oldMessages.keys()) messages.delete([session.id, id]);
          if (!sameMetadata(old, session)) {
            const { messages: history, attachment, ...value } = session;
            sessions.put({ ...value, messageIds: history.map(m => m.id), attachmentKey: attachment ? pictureKey(attachment) : null } satisfies SessionRecord, session.id);
          }
        }
        for (const old of previous.values()) {
          sessions.delete(old.id);
          for (const message of old.messages) messages.delete([old.id, message.id]);
        }
        for (const [key, image] of liveImages) if (replace || !savedImages.has(key)) images.put({ key, image } satisfies ImageRecord, key);
        if (!replace) for (const key of savedImages) if (!liveImages.has(key)) images.delete(key);
        revision = onDiskRevision + 1;
        meta.put({ format: 2, revision, activeId: state.activeId, preferences: state.preferences, sessionIds: state.sessions.map(s => s.id) } satisfies Header, 'current');
      } catch (error) { tx.abort(); reject(error); }
    };
    tx.oncomplete = () => { savedSnapshot = state; savedRevision = revision; savedImages = new Set(liveImages.keys()); resolve(); };
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error('本地保存已中止'));
  });
}

export function saveState(state: ChatState): Promise<void> {
  // Serialize diffs and only advance the reference cache on transaction commit.
  const saved = writes.then(() => persist(state));
  writes = saved.catch(() => {});
  return saved;
}

if (import.meta.hot) import.meta.hot.dispose(() => { void connection?.then(db => db.close(), () => {}); });
