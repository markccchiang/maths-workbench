'use strict';
// Small helpers every page uses: escaping, formulas, settings kept in this browser, copying, short messages, light and dark.
const Base = (() => {
  const $ = s => document.querySelector(s), E = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const store = { get: k => { try { return JSON.parse(localStorage[k] || 'null') } catch { return null } }, set: (k, v) => { try { localStorage[k] = JSON.stringify(v) } catch { } } };
  const tex = t => { try { return katex.renderToString('\\displaystyle ' + t, { throwOnError: false, strict: false }) } catch { return E(t) } };
  let tt; const toast = m => { const t = $('#toast'); t.textContent = m; t.classList.add('on'); clearTimeout(tt); tt = setTimeout(() => t.classList.remove('on'), 1600) };
  async function copy(t, m) { try { await navigator.clipboard.writeText(t) } catch { const a = document.createElement('textarea'); a.value = t; document.body.append(a); a.select(); document.execCommand('copy'); a.remove() } toast(m) }
  const theme = () => { const d = document.documentElement.dataset, v = d.theme === 'dark' ? 'light' : 'dark'; d.theme = v; try { localStorage.grTheme = v } catch { } };
  return { $, E, store, tex, toast, copy, theme };
})();
