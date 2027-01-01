// Only the public site token from Web Analytics belongs here.
(() => {
  'use strict';
  const token = 'a04a21c60c7b4ffc8ba42c2e7b12984e';
  if (location.origin !== 'https://sidongliu.github.io' ||
      !location.pathname.startsWith('/genesis-trilogy/') ||
      document.getElementById('analytics-choice')) return;

  const zh = document.documentElement.lang.startsWith('zh');
  const key = 'genesis-trilogy:analytics:v1';
  const panel = document.createElement('details');
  panel.id = 'analytics-choice';
  panel.style.cssText = 'font-size:.9rem;max-width:100%;flex-basis:100%';
  const label = document.createElement('summary');
  label.style.cursor = 'pointer';
  const note = document.createElement('p');
  note.textContent = zh
    ? '为改进本站，您可以允许 Cloudflare 统计访问次数、浏览量、国家或地区、来源网站、热门页面及加载性能。Cloudflare 会接收 IP 地址用于判断大致地区，数据可能在境外处理。统计不使用 Cookie 或用户指纹。仅在本浏览器保存同意选择 90 天，可随时关闭。'
    : 'To help improve this site, you can allow Cloudflare to measure visits, page views, country or region, referring sites, popular pages and load performance. Cloudflare receives your IP address to estimate location and may process data abroad. No analytics cookies or fingerprinting. This browser remembers your permission for 90 days. You can turn it off at any time.';
  const info = document.createElement('a');
  info.href = 'https://www.cloudflare.com/privacypolicy/';
  info.textContent = zh ? 'Cloudflare 隐私政策' : 'Cloudflare privacy policy';
  note.append(' ', info);
  const toggle = document.createElement('button');
  toggle.type = 'button';
  panel.append(label, note, toggle);
  (document.querySelector('footer') || document.body).append(panel);
  function allowed() {
    try { return Number(localStorage.getItem(key)) > Date.now(); }
    catch { return false; }
  }
  function load() {
    const script = document.createElement('script');
    script.type = 'module';
    script.src = 'https://static.cloudflareinsights.com/beacon.min.js';
    script.dataset.cfBeacon = JSON.stringify({token});
    script.crossOrigin = 'anonymous';
    document.body.append(script);
  }
  let enabled = allowed();
  function render() {
    label.textContent = zh ? '访问统计与隐私 · ' + (enabled ? '已允许' : '未允许')
                           : 'Analytics and privacy · ' + (enabled ? 'Allowed' : 'Off');
    toggle.textContent = zh ? (enabled ? '关闭统计' : '允许统计')
                            : (enabled ? 'Turn off analytics' : 'Allow analytics');
  }
  toggle.onclick = () => {
    try {
      if (enabled) localStorage.removeItem(key);
      else localStorage.setItem(key, String(Date.now() + 90 * 86400000));
    } catch {
      toggle.textContent = zh ? '浏览器无法保存设置' : 'Browser storage unavailable';
      return;
    }
    if (enabled) location.reload();
    else { enabled = true; render(); load(); }
  };
  addEventListener('storage', () => { if (enabled && !allowed()) location.reload(); });
  addEventListener('pageshow', e => { if (e.persisted && enabled !== allowed()) location.reload(); });
  render();
  if (enabled) load();
})();
