// Only the public site token from Web Analytics belongs here.
(() => {
  'use strict';
  const token = 'a04a21c60c7b4ffc8ba42c2e7b12984e';
  if (location.origin !== 'https://sidongliu.github.io' ||
      !location.pathname.startsWith('/genesis-trilogy/') ||
      document.getElementById('analytics-choice')) return;

  const zh = document.documentElement.lang.startsWith('zh');
  const key = 'genesis-trilogy:analytics:v1';
  const privacy = document.createElement('button');
  privacy.type = 'button';
  privacy.className = 'privacy-link';
  privacy.textContent = zh ? '隐私' : 'Privacy';
  privacy.setAttribute('aria-haspopup', 'dialog');
  const panel = document.createElement('dialog');
  panel.id = 'analytics-choice';
  panel.setAttribute('aria-labelledby', 'analytics-heading');
  const label = document.createElement('strong');
  label.id = 'analytics-heading';
  const close = document.createElement('button');
  close.type = 'button';
  close.textContent = zh ? '返回' : 'Close';
  close.autofocus = true;
  close.onclick = () => panel.close();
  privacy.onclick = () => panel.showModal();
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
  panel.append(label, note, toggle, close);
  (document.querySelector('footer') || document.body).append(privacy);
  document.body.append(panel);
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

  // Both languages read one aggregate. This does not send an analytics event.
  const source = 'https://raw.githubusercontent.com/sidongliu/genesis-trilogy/visits/visits.json';
  let displayed = 0, lastRead = 0, snapshot;
  const counts = document.createElement('div');
  counts.className = 'visit-counts';
  const london = new Intl.DateTimeFormat('en-GB', {
    timeZone: 'Europe/London', year: 'numeric', month: '2-digit', day: '2-digit'
  });
  const updatedFormat = new Intl.DateTimeFormat(zh ? 'zh-CN' : 'en-GB', {
    timeZone: 'Europe/London', year: 'numeric', month: 'short', day: 'numeric',
    hour: '2-digit', minute: '2-digit', hourCycle: 'h23'
  });
  function showVisits(data) {
    const {total, today, updated} = data;
    const at = Date.parse(updated);
    if (!Number.isSafeInteger(total) || !Number.isSafeInteger(today) ||
        total < today || today < 0 || !Number.isFinite(at) || at < displayed) return;
    const sameDay = london.format(at) === london.format(new Date());
    const count = (label, value) => {
      const item = document.createElement('span');
      const number = document.createElement('strong');
      number.textContent = value.toLocaleString(zh ? 'zh-CN' : 'en-GB');
      item.append(label + ' ', number);
      return item;
    };
    const time = document.createElement('time');
    time.dateTime = updated;
    time.textContent = (zh ? '更新于 ' : 'Updated ') + updatedFormat.format(at) +
      (zh ? '（英国时间）' : ' UK time');
    counts.replaceChildren(
      count(zh ? '累计访问' : 'Total Visits', total),
      count(sameDay ? (zh ? '今日访问' : 'Visits Today') :
        (zh ? '上次更新当日访问' : 'Visits on last update date'), today), time);
    privacy.after(counts);
    displayed = at;
    snapshot = data;
  }
  async function readVisits(cache) {
    const response = await fetch(source, {cache, credentials: 'omit', referrerPolicy: 'no-referrer'});
    if (!response.ok) throw new Error('No visit snapshot');
    showVisits(await response.json());
  }
  // A failed refresh never replaces a valid snapshot with zero.
  function refreshVisits() {
    if (document.hidden) return;
    if (snapshot) showVisits(snapshot);
    if (Date.now() - lastRead < 300000) return;
    lastRead = Date.now();
    readVisits('default').catch(() => readVisits('force-cache')).catch(() => {});
  }
  function nextHour() {
    // Relabel stale figures at the hour and fetch after the scheduled :07 refresh.
    const delay = 3600000 - Date.now() % 3600000;
    setTimeout(() => {
      if (snapshot) showVisits(snapshot);
      setTimeout(refreshVisits, 17 * 60000);
      nextHour();
    }, delay);
  }
  refreshVisits();
  nextHour();
  document.addEventListener('visibilitychange', refreshVisits);
})();
