import type { Page } from '@playwright/test';
import type { ChatState } from '../../src/chat';
export function historyFixture(turns?: number): ChatState;
export function seedHistory(page: Page, turns?: number): Promise<void>;
