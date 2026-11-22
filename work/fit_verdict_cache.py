"""Reuse only exact candidate text checked with the same checker source/policy."""
from pathlib import Path
import hashlib,json,sqlite3

class FitVerdictCache:
    def __init__(self,config,database=None):
        config=Path(config);cfg=json.loads(config.read_text(encoding='utf-8'))
        engine=Path(cfg['engine']);h=hashlib.sha256(config.read_bytes())
        sources=sorted(engine.rglob('*.py'))+[config.with_name('strict_policy_v041.py'),config.with_name('audit_maimuridx.py')]
        for file in sources:
            if file.is_file():h.update(str(file.relative_to(engine) if file.is_relative_to(engine) else file.name).encode());h.update(file.read_bytes())
        self.policy=h.hexdigest()
        database=Path(database) if database else config.parent.parent/'output-mct-v4/fit-verdict-cache.sqlite'
        database.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(database,timeout=30)
        self.db.execute('CREATE TABLE IF NOT EXISTS verdicts(policy TEXT, content TEXT, passed INTEGER NOT NULL, PRIMARY KEY(policy,content))')
    def key(self,text):return hashlib.sha256(text.encode('utf-8')).hexdigest()
    def get(self,text):
        row=self.db.execute('SELECT passed FROM verdicts WHERE policy=? AND content=?',(self.policy,self.key(text))).fetchone()
        return bool(row[0]) if row else None
    def put(self,text,passed):
        if type(passed) is not bool:raise ValueError('Expected checker verdict')
        self.db.execute('INSERT OR REPLACE INTO verdicts VALUES(?,?,?)',(self.policy,self.key(text),int(passed)))
    def flush(self):self.db.commit()
    def close(self):self.db.close()
