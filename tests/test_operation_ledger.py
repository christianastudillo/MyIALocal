from __future__ import annotations
import importlib.util
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

spec=importlib.util.spec_from_file_location('operation_ledger','/mnt/data/operation_ledger.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'memory.db'
    ledger=mod.OperationLedger(path)
    action=ledger.propose('crear_tarea',{'titulo':'estudiar'})
    assert len(ledger.pending())==1
    ledger2=mod.OperationLedger(path)
    assert len(ledger2.pending())==1
    with ThreadPoolExecutor(max_workers=8) as pool:
        results=list(pool.map(lambda _: ledger2.decide(action['approval_id'],True),range(20)))
    assert sum(r['status']=='claimed' for r in results)==1,results
    ledger2.finish(action['approval_id'],'Hecho','Tarea guardada')
    assert ledger.decide(action['approval_id'],True)['already_processed']
    assert ledger.history()[0]['status']=='completed'
    reject=ledger.propose('guardar_nota',{'texto':'privado'})
    assert ledger.decide(reject['approval_id'],False)['status']=='rejected'
    expire=ledger.propose('guardar_nota',{'texto':'caduca'},ttl=1)
    import time
    time.sleep(1.05)
    assert ledger.decide(expire['approval_id'],True)['status']=='expired_or_unknown'
    uncertain=ledger.propose('crear_tarea',{'titulo':'incierto'})
    assert ledger.decide(uncertain['approval_id'],True)['status']=='claimed'
    ledger3=mod.OperationLedger(path)
    assert ledger3.decide(uncertain['approval_id'],True)['status']=='executing'
    assert ledger3.history()[0]['status']=='executing'
    print('PASS: persistence, concurrent single-claim, rejection, expiry, restart uncertainty')
