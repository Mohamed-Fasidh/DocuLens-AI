import json
import pytest
from rag import chunks, validate, REFUSAL

@pytest.mark.parametrize('size',[300,800])
def test_chunks(size):
    rows=chunks(size)
    assert len(rows)>=3
    assert all(0<len(r['text'])<=size for r in rows)
    assert len({r['id'] for r in rows})==len(rows)

@pytest.mark.parametrize('raw',['bad','{}','null','[]','{"answer":"Mars","evidence":[]}','{"answer":"Mars","evidence":[{"source":2,"quote":"Mars"}]}','{"answer":"Mars","evidence":[{"source":1,"quote":"Venus"}]}'])
def test_invalid(raw):
    assert validate(raw,[{'text':'Mars'}])==(REFUSAL,[])

def test_valid():
    assert validate(json.dumps({'answer':'Mars','evidence':[{'source':1,'quote':'Mars'}]}),[{'text':'Mars'}])[0]=='Mars'
