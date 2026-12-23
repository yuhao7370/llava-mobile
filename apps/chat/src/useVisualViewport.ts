import { useLayoutEffect } from 'react';

/** Follow keyboard-visible space without moving focus or changing pinch zoom. */
export function useVisualViewport() {
  useLayoutEffect(() => {
    const viewport = window.visualViewport;
    const style = document.documentElement.style;
    let frame = 0;
    const update = () => {
      const zoomed = viewport && Math.abs(viewport.scale - 1) > 0.01;
      // Zoom should magnify the layout, but real window changes (rotation,
      // native IME resizing) must still replace a previous pixel height.
      const height = zoomed ? innerHeight : Math.min(innerHeight, viewport?.height || innerHeight);
      const top = zoomed ? 0 : Math.max(0, Math.min(viewport?.offsetTop || 0, innerHeight - height));
      style.setProperty('--viewport-height', `${height}px`);
      style.setProperty('--viewport-top', `${top}px`);
    };
    const schedule = () => { cancelAnimationFrame(frame); frame = requestAnimationFrame(update); };
    update();
    addEventListener('resize', schedule);
    viewport?.addEventListener('resize', schedule);
    viewport?.addEventListener('scroll', schedule);
    return () => {
      cancelAnimationFrame(frame);
      removeEventListener('resize', schedule);
      viewport?.removeEventListener('resize', schedule);
      viewport?.removeEventListener('scroll', schedule);
      style.removeProperty('--viewport-height'); style.removeProperty('--viewport-top');
    };
  }, []);
}
