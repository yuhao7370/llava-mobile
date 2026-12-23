"""Create a transferable, SHA-verified ZIP from the sealed Android model pack."""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
from llava_mobile.jobs import write_json

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    catalog=json.loads((ROOT/'apps/chat/src-tauri/mobile-qwen.json').read_text(encoding="utf-8"))
    pack=ROOT/'dist/models'/catalog['id']
    if json.loads((pack/'mobile-model.json').read_text(encoding="utf-8")) != catalog: raise ValueError('catalog_mismatch')
    for mode in ['resident','compact','hybrid']:
        report=json.loads((ROOT/f'.dev/qwen/rust-{mode}-latest.json').read_text(encoding="utf-8"))
        if report['status']!='succeeded': raise ValueError('native_verification_required')
        rows=[json.loads(line) for line in (Path(report['report_path']).parent/'native.log').read_text(encoding="utf-8").splitlines() if line.startswith('{')]
        for row in rows:
            if 'result' in row and row['result']['metrics']['modelFingerprint'] != catalog['fingerprint']: raise ValueError('verified_identity_mismatch')
        if not rows[-1].get('passed'): raise ValueError('incomplete_native_verification')
    for record in catalog['files']:
        path=pack/record['path']
        if path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']: raise ValueError('pack_integrity: '+record['path'])
    source=json.loads((ROOT/'models/manifests/qwen3.5-0.8b-source.json').read_text(encoding="utf-8"))
    shutil.copyfile(Path(source['bundle_path'])/'LICENSE',pack/'LICENSE')
    shutil.copyfile(Path(source['bundle_path'])/'README.md',pack/'SOURCE-MODEL-CARD.md')
    (pack/'README.txt').write_text('''Qwen3.5-0.8B Android QA 模型包（v0.6.0）

请安装使用同一份模型清单构建的 llava-chat-0.6.0-qa-arm64-release.apk，把此文件夹完整复制到手机。
打开顶部模型菜单，选择 Qwen3.5 0.8B 和运行模式，点击“导入模型”，
选择本 README 所在的 qwen3.5-0.8b-mobile-v1 文件夹。不能直接选择 ZIP。
应用会校验每个文件的大小和 SHA256，然后复制到应用私有目录。
导入期间保持应用前台，首次导入需额外约 3.5 GB 空间；成功后可删除手机上的源文件夹。

标准：全部解码层常驻，速度较快。
平衡：保留前 12 个解码层，其余按层加载。
省内存：单层加载，保存卷积/递归状态和 KV，复用临时内存；速度较慢。
三种模式均为本机 CPU，未接入 GPU/NPU。默认使用省内存模式。
为保留系统余量，Qwen 标准、平衡、省内存模式启动所需 MemAvailable 分别为 5、4、1.5 GiB。
这是保守启动门槛，不是 Android 实测峰值。后台切换会取消推理。

模型：Qwen/Qwen3.5-0.8B，revision 2fc06364715b967f1860aea9cf38778875588b17。
24 个 FP32 ExecuTorch 解码层、固定 320×320 视觉组件、单份 BF16 共享词嵌入/输出权重。
处理图片时居中裁切为正方形，使用 100 个视觉 token；上下文 512，最多输出 64 token。
支持中文文本、单图问答、历史追问；不含视频、工具调用和思考模式。
MTP 未导出。模型原始许可见 LICENSE，原始模型卡见 SOURCE-MODEL-CARD.md。

测试：Windows 上的 APK 同源 Rust/C++ 代码通过三种模式的 token、像素、mRoPE、
文字/图片生成、取消/重启验证。Android ARM64 release 已构建，但尚无真机验证。
详细证据：项目 docs/mobile-backends.md 和 docs/experiments/2026-10-01-mobile-backends.json。
''',encoding='utf-8')
    archive=pack.parent/(catalog['id']+'.zip'); temporary=archive.with_suffix('.zip.partial')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for path in sorted(pack.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(pack.parent).as_posix())
    # CRC for every member and SHA256 for every runtime file in the ZIP.
    with zipfile.ZipFile(temporary) as z:
        if z.testzip() is not None: raise ValueError('zip_crc')
        for record in catalog['files']:
            with z.open(catalog['id']+'/'+record['path']) as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=record['sha256']: raise ValueError('zip_integrity')
    temporary.replace(archive)
    digest=sha(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{digest}  {archive.name}\n',encoding='ascii')
    receipt={'archive':str(archive),'archiveBytes':archive.stat().st_size,'sha256':digest,'modelId':catalog['id'],
        'fingerprint':catalog['fingerprint'],'runtimeFiles':len(catalog['files']),'runtimeBytes':catalog['totalBytes'],
        'allFileHashesVerified':True,'zipCrcVerified':True,'androidDeviceVerified':False}
    write_json(archive.with_suffix('.zip.verification.json'),receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
