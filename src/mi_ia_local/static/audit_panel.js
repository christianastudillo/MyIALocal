/* Nathaly 1.1: historial de operaciones, solo lectura. */
(() => {
  'use strict';
  if (document.getElementById('nathaly-audit')) return;
  const css = document.createElement('style');
  css.textContent = `
  #nathaly-audit {font:14px system-ui,sans-serif;color:#eaf1ff;position:fixed;z-index:2147482900;left:16px;bottom:16px}
  #nathaly-audit *{box-sizing:border-box} #nathaly-audit button,#nathaly-audit select{font:inherit;border-radius:9px;border:1px solid #7191bd;padding:8px;background:#203653;color:#fff;cursor:pointer}
  #nathaly-audit button:focus-visible,#nathaly-audit select:focus-visible{outline:3px solid #facc15;outline-offset:2px}
  #nathaly-audit .au-window{width:min(760px,calc(100vw - 32px));max-height:min(78vh,700px);overflow:auto;background:#101d31;border:1px solid #5879a4;border-radius:16px;box-shadow:0 15px 40px #0009;padding:18px;margin-bottom:10px}
  #nathaly-audit .au-head{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
  #nathaly-audit h2{font-size:19px;margin:0} #nathaly-audit .au-controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:15px 0}
  #nathaly-audit .au-grid{display:grid;grid-template-columns:1.1fr 1fr 1fr;gap:8px}
  #nathaly-audit .au-row{display:contents} #nathaly-audit .au-cell{background:#1b2c47;padding:10px;border-radius:8px;overflow-wrap:anywhere}
  #nathaly-audit .au-muted{color:#b9cce6;font-size:12px} #nathaly-audit .au-badge{font-weight:700}
  #nathaly-audit .au-pending{color:#facc15} #nathaly-audit .au-completed{color:#86efac} #nathaly-audit .au-failed,#nathaly-audit .au-executing{color:#fda4af}
  #nathaly-audit .au-footer{display:flex;gap:10px;align-items:center;margin-top:12px;flex-wrap:wrap}
  #nathaly-audit [hidden]{display:none!important}
  @media(max-width:480px){#nathaly-audit .au-grid{grid-template-columns:1fr} #nathaly-audit .au-heading{display:none} #nathaly-audit .au-cell{padding:8px}}
  @media(prefers-color-scheme:light){#nathaly-audit{color:#14243c} #nathaly-audit .au-window{background:#f8fbff;border-color:#b2c3d9} #nathaly-audit .au-cell{background:#e7eff9} #nathaly-audit .au-muted{color:#3b506b} #nathaly-audit .au-pending{color:#815a00} #nathaly-audit .au-completed{color:#12643c} #nathaly-audit .au-failed,#nathaly-audit .au-executing{color:#a01b31}}
  `;
  document.head.append(css);
  const root=document.createElement('aside');root.id='nathaly-audit';root.setAttribute('aria-label','Auditoría de operaciones');
  const launch=document.createElement('button');launch.type='button';launch.textContent='🛡️ Historial de seguridad';
  const panel=document.createElement('section');panel.className='au-window';panel.hidden=true;
  const head=document.createElement('div');head.className='au-head';
  const title=document.createElement('h2');title.textContent='Historial de operaciones';
  const close=document.createElement('button');close.type='button';close.textContent='Cerrar';head.append(title,close);
  const desc=document.createElement('p');desc.className='au-muted';desc.textContent='Registro local SQLite. Los argumentos privados no se muestran. “En ejecución” tras un reinicio requiere revisión manual.';
  const controls=document.createElement('div');controls.className='au-controls';
  const filterLabel=document.createElement('label');filterLabel.textContent='Estado: ';
  const filter=document.createElement('select');
  for(const [value,label] of [['','Todos'],['pending','Pendiente'],['executing','En ejecución'],['completed','Completada'],['failed','Fallida'],['rejected','Rechazada'],['expired','Caducada']]){const o=document.createElement('option');o.value=value;o.textContent=label;filter.append(o)}
  filterLabel.append(filter);
  const reload=document.createElement('button');reload.type='button';reload.textContent='Actualizar';controls.append(filterLabel,reload);
  const summary=document.createElement('p');summary.setAttribute('aria-live','polite');summary.className='au-muted';
  const grid=document.createElement('div');grid.className='au-grid';
  const footer=document.createElement('div');footer.className='au-footer';
  const prev=document.createElement('button');prev.type='button';prev.textContent='Anterior';
  const next=document.createElement('button');next.type='button';next.textContent='Siguiente';
  const pageText=document.createElement('span');footer.append(prev,pageText,next);
  panel.append(head,desc,controls,summary,grid,footer);root.append(panel,launch);document.body.append(root);
  const labels={pending:'Pendiente',executing:'En ejecución',completed:'Completada',failed:'Fallida',rejected:'Rechazada',expired:'Caducada'};
  const tools={crear_tarea:'Crear tarea',guardar_nota:'Guardar nota',completar_tarea:'Completar tarea'};
  let rows=[],page=0;const pageSize=10;
  function cell(value,klass=''){const d=document.createElement('div');d.className='au-cell '+klass;d.textContent=value;return d}
  function when(ts){if(typeof ts!=='number'||!Number.isFinite(ts))return 'Sin fecha';return new Date(ts*1000).toLocaleString('es-EC')}
  function draw(){const filtered=rows.filter(x=>!filter.value||x.status===filter.value);const pages=Math.max(1,Math.ceil(filtered.length/pageSize));page=Math.min(page,pages-1);grid.replaceChildren();
    for(const label of ['Herramienta / ID','Estado','Fecha / resultado'])grid.append(cell(label,'au-heading'));
    for(const r of filtered.slice(page*pageSize,(page+1)*pageSize)){
      const a=cell((tools[r.tool]||r.tool||'Desconocida')+'\n'+String(r.approval_id||'').slice(0,10)+'…');a.style.whiteSpace='pre-line';
      const b=cell(labels[r.status]||r.status||'Desconocido','au-badge au-'+r.status);
      const c=cell(when(r.created_at)+(r.label?' · '+r.label:''));grid.append(a,b,c);
    }
    summary.textContent=`${filtered.length} operación(es) en los últimos ${rows.length} registros disponibles. Los registros más antiguos pueden no aparecer.`;
    pageText.textContent=`Página ${page+1} de ${pages}`;prev.disabled=page===0;next.disabled=page>=pages-1;
  }
  async function load(){reload.disabled=true;summary.textContent='Consultando historial local…';try{
    const res=await fetch('/api/tools/history?limit=100',{credentials:'same-origin',cache:'no-store'});
    if(!res.ok)throw new Error(`HTTP ${res.status}`);
    const data=await res.json();if(!Array.isArray(data.operations))throw new Error('Formato de respuesta inesperado');
    rows=data.operations;page=0;draw();
  }catch(e){summary.textContent=`No se pudo cargar el historial: ${e.message}. Comprueba NATHALY_PASSWORD y la conexión local.`;grid.replaceChildren();footer.hidden=true}
  finally{reload.disabled=false}}
  launch.addEventListener('click',()=>{panel.hidden=false;launch.hidden=true;footer.hidden=false;load()});
  close.addEventListener('click',()=>{panel.hidden=true;launch.hidden=false;launch.focus()});
  reload.addEventListener('click',load);filter.addEventListener('change',()=>{page=0;draw()});
  prev.addEventListener('click',()=>{page=Math.max(0,page-1);draw()});next.addEventListener('click',()=>{page++;draw()});
})();
