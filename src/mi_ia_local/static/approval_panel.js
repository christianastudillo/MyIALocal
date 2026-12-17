/* Nathaly 1.1: panel de aprobaciones. No requiere bibliotecas externas. */
(() => {
  'use strict';
  if (document.getElementById('nathaly-approvals')) return;
  const style = document.createElement('style');
  style.textContent = `
    #nathaly-approvals { position:fixed; right:16px; bottom:16px; z-index:2147483000; width:min(420px,calc(100vw - 32px)); font:14px system-ui,sans-serif; color:#eaf2ff; }
    #nathaly-approvals .na-shell { background:#101c31; border:1px solid #42638d; border-radius:16px; box-shadow:0 14px 45px #0008; padding:16px; max-height:min(75vh,650px); overflow:auto; }
    #nathaly-approvals h2 { font-size:17px; margin:0 0 8px; color:#fff; }
    #nathaly-approvals .na-item { border-top:1px solid #42536d; padding:12px 0; }
    #nathaly-approvals .na-meta { color:#c3d4ee; font-size:12px; margin:6px 0; }
    #nathaly-approvals .na-args { white-space:pre-wrap; overflow-wrap:anywhere; background:#1b2c47; border-radius:8px; padding:10px; max-height:140px; overflow:auto; font-size:12px; }
    #nathaly-approvals button { cursor:pointer; border:1px solid #7698c3; border-radius:9px; padding:9px 12px; margin:8px 8px 0 0; font-weight:600; }
    #nathaly-approvals .na-yes { background:#155c40; color:#fff; }
    #nathaly-approvals .na-no { background:#642c38; color:#fff; }
    #nathaly-approvals .na-close { float:right; background:#243954; color:#fff; }
    #nathaly-approvals button:focus-visible { outline:3px solid #facc15; outline-offset:2px; }
    #nathaly-approvals button:disabled { opacity:.55; cursor:wait; }
    #nathaly-approvals .na-status { color:#d7e6fa; margin:8px 0 0; }
    @media(prefers-color-scheme:light){ #nathaly-approvals .na-shell { background:#f7fbff; color:#14243c; border-color:#a5b9d3; } #nathaly-approvals h2{color:#14243c;} #nathaly-approvals .na-meta{color:#3e526c;} #nathaly-approvals .na-args{background:#e6eff9;} #nathaly-approvals .na-status{color:#344a65;} }
  `;
  document.head.append(style);
  const root = document.createElement('aside');
  root.id = 'nathaly-approvals';
  root.setAttribute('aria-label', 'Confirmaciones de seguridad de Nathaly');
  root.hidden = true;
  const shell = document.createElement('section'); shell.className = 'na-shell';
  const close = document.createElement('button'); close.type = 'button'; close.className = 'na-close'; close.textContent = 'Ocultar';
  const title = document.createElement('h2'); title.textContent = '🛡️ Acciones pendientes de autorización';
  const info = document.createElement('p'); info.className = 'na-meta'; info.textContent = 'Revisa cada acción antes de aprobar. Una autorización caduca a los 120 segundos.';
  const list = document.createElement('div');
  const status = document.createElement('p'); status.className = 'na-status'; status.setAttribute('role','status'); status.setAttribute('aria-live','polite');
  shell.append(close,title,info,list,status); root.append(shell); document.body.append(root);
  const hiddenIds = new Set();
  let busy = false, collapsed = false;
  close.addEventListener('click', () => { collapsed = true; root.hidden = true; });
  const names = {crear_tarea:'Crear tarea',guardar_nota:'Guardar nota',completar_tarea:'Completar tarea'};
  const text = (tag,value,cls) => { const el=document.createElement(tag); if(cls)el.className=cls; el.textContent=value; return el; };
  async function decide(item, approve, buttons) {
    buttons.forEach(b => b.disabled = true);
    status.textContent = 'Enviando decisión…';
    try {
      const response = await fetch('/api/tools/approval', {
        method:'POST', credentials:'same-origin', cache:'no-store',
        headers:{'Content-Type':'application/json','X-Nathaly-Approval':'1'},
        body:JSON.stringify({approval_id:item.approval_id,approve})
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      hiddenIds.add(item.approval_id);
      status.textContent = data.status === 'completed' ? `Acción ejecutada: ${data.result || 'completada'}` :
        data.status === 'rejected' ? 'Acción rechazada; no se ejecutó.' : `Resultado: ${data.status}`;
      await refresh();
    } catch (err) {
      status.textContent = `No se pudo registrar la decisión (${err.message}). Comprueba el estado antes de reintentar.`;
      buttons.forEach(b => b.disabled = false);
    }
  }
  async function refresh() {
    if (busy || document.hidden) return;
    busy = true;
    try {
      const response = await fetch('/api/tools/pending', {credentials:'same-origin',cache:'no-store'});
      if (response.status === 403 || response.status === 401) { root.hidden=true; return; }
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const items = (Array.isArray(data.pending_approvals) ? data.pending_approvals : []).filter(x => !hiddenIds.has(x.approval_id));
      if (!items.length) { root.hidden = true; collapsed = false; list.replaceChildren(); return; }
      if (collapsed) return;
      root.hidden = false;
      list.replaceChildren();
      for (const item of items.slice(0,20)) {
        const row = document.createElement('article'); row.className = 'na-item';
        row.append(text('strong',names[item.tool] || item.tool));
        row.append(text('div',`Riesgo: escritura local · ${Math.max(0,Math.ceil(Number(item.expires_in_seconds)||0))} s restantes`,'na-meta'));
        row.append(text('pre',JSON.stringify(item.arguments || {},null,2),'na-args'));
        const yes = text('button','✓ Aprobar','na-yes'); yes.type='button';
        const no = text('button','✕ Rechazar','na-no'); no.type='button';
        yes.addEventListener('click',()=>decide(item,true,[yes,no]));
        no.addEventListener('click',()=>decide(item,false,[yes,no]));
        row.append(yes,no); list.append(row);
      }
    } catch(err) { if (!root.hidden) status.textContent=`No se pudieron actualizar las autorizaciones: ${err.message}`; }
    finally { busy = false; }
  }
  refresh();
  const timer = window.setInterval(refresh,2000);
  window.addEventListener('pagehide',()=>window.clearInterval(timer),{once:true});
})();
