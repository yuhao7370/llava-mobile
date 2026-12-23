import type { ImageAttachment } from './chat';

export async function readImage(file: File): Promise<ImageAttachment> {
  if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) throw new Error('请选择 JPG、PNG 或 WebP 图片');
  if (file.size > 8 * 1024 * 1024) throw new Error('图片超过 8MB，请选择较小的图片');
  const url = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error('无法读取图片，请重新选择'));
    reader.readAsDataURL(file);
  });
  const dimensions = await new Promise<{ width: number; height: number }>((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight });
    image.onerror = () => reject(new Error('这张图片无法打开，请尝试其他文件'));
    image.src = url;
  });
  if (dimensions.width * dimensions.height > 20_000_000) throw new Error('图片分辨率过大，请使用 2000 万像素以内的图片');
  return { name: file.name, url, ...dimensions };
}
