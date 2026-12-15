"""Local page to label a validation sheet of p70 with the keyboard.

Serves one triple at a time (question, reference answers, candidate answer) on 127.0.0.1 and writes every label
into the last column of the sheet as soon as a key is pressed, so the work can be interrupted and resumed.  The
page shows nothing else: no reader, policy, lexical score or judgment, as p70_PREESPECIFICACION.md requires.
Nothing leaves the machine.

Keys: right arrow or C = correct, left arrow or I = incorrect, up arrow or Backspace = previous triple.

Usage: python p70c_label_sheet.py [validation_random_200.csv|validation_disagreements_100.csv] [port]
"""
import csv
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SHEET = Path.home() / "replica_cohen" / "judge" / (sys.argv[1] if len(sys.argv) > 1 else "validation_random_200.csv"); PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765; LABEL = "label (correct / incorrect)"

PAGE = """<!doctype html><meta charset="utf-8"><title>Etiquetar respuestas</title>
<style>
body{font-family:system-ui,sans-serif;background:#f4f4f1;color:#1c1c1c;margin:0;display:flex;justify-content:center}
main{max-width:820px;width:100%;padding:24px 16px}
.bar{height:8px;background:#ddd;border-radius:4px;overflow:hidden}.bar div{height:100%;background:#2f6f4f}
.n{color:#666;margin:8px 0 20px;font-size:15px}
.box{background:#fff;border:1px solid #ddd;border-radius:8px;padding:16px 20px;margin-bottom:14px}
.t{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:#777;margin-bottom:6px}
.q{font-size:20px;line-height:1.4}.a{font-size:26px;font-weight:600;line-height:1.3}
.row{display:flex;gap:14px}.row .box{flex:1}
button{font-size:18px;padding:14px;border-radius:8px;border:1px solid #bbb;background:#fff;cursor:pointer;flex:1}
#bi{border-color:#a33;color:#a33}#bc{border-color:#2f6f4f;color:#2f6f4f}
.cur{margin:10px 0;font-size:15px;color:#555;min-height:20px}
.help{color:#666;font-size:14px;line-height:1.5;margin-top:18px}
</style><main>
<div class="bar"><div id="p"></div></div><div class="n" id="n"></div>
<div class="box"><div class="t">Pregunta</div><div class="q" id="q"></div></div>
<div class="row"><div class="box"><div class="t">Respuesta de referencia</div><div class="a" id="r"></div></div>
<div class="box"><div class="t">Respuesta a calificar</div><div class="a" id="c"></div></div></div>
<div class="cur" id="cur"></div>
<div class="row"><button id="bi">&larr; Incorrecta (I)</button><button id="bb">&uarr; Anterior</button><button id="bc">Correcta (C) &rarr;</button></div>
<div class="help">Correcta si da la misma respuesta que alguna referencia, aunque use otras palabras o tenga m&aacute;s o menos detalle.
Incorrecta si da otra respuesta, no responde o dice que no se sabe. Cada tecla guarda al instante; se puede cerrar y volver.</div>
</main><script>
let R=[],i=0;
function show(){const d=R.filter(x=>x.label).length;document.getElementById('p').style.width=(100*d/R.length)+'%';
 if(i>=R.length){i=R.length-1}const x=R[i];
 document.getElementById('n').textContent=(i+1)+' de '+R.length+' · etiquetadas '+d+(d==R.length?' · TERMINADO, ya puedes cerrar':'');
 document.getElementById('q').textContent=x.question;document.getElementById('r').textContent=x.ref;document.getElementById('c').textContent=x.cand||'(vacía)';
 document.getElementById('cur').textContent=x.label?('Etiqueta guardada: '+(x.label=='correct'?'correcta':'incorrecta')):'';}
async function put(l){R[i].label=l;await fetch('/label',{method:'POST',body:JSON.stringify({id:R[i].id,label:l})});
 let j=R.findIndex((x,k)=>k>i&&!x.label);if(j<0)j=R.findIndex(x=>!x.label);i=j<0?Math.min(i+1,R.length-1):j;show();}
function back(){if(i>0){i--;show()}}
document.addEventListener('keydown',e=>{if(e.key=='ArrowRight'||e.key=='c'||e.key=='C')put('correct');else if(e.key=='ArrowLeft'||e.key=='i'||e.key=='I')put('incorrect');else if(e.key=='ArrowUp'||e.key=='Backspace'){e.preventDefault();back()}});
document.getElementById('bc').onclick=()=>put('correct');document.getElementById('bi').onclick=()=>put('incorrect');document.getElementById('bb').onclick=back;
fetch('/rows').then(r=>r.json()).then(d=>{R=d;const j=R.findIndex(x=>!x.label);i=j<0?0:j;show()});
</script>"""


def read():
    return list(csv.DictReader(open(SHEET, newline="")))


def write(rows):
    """Rewrites the sheet through a temporary file, so an interruption never leaves it half written."""
    tmp = SHEET.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.replace(tmp, SHEET)


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind):
        self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/rows":
            return self.send(json.dumps([{"id": r["id"], "question": r["question"], "ref": r["reference answers"], "cand": r["candidate answer"], "label": r[LABEL].strip().lower()} for r in read()]).encode(), "application/json")
        self.send(PAGE.encode(), "text/html; charset=utf-8")

    def do_POST(self):
        x = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); rows = read()
        assert x["label"] in ("correct", "incorrect")
        for r in rows:
            if r["id"] == x["id"]:
                r[LABEL] = x["label"]
        write(rows); self.send(b"{}", "application/json")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"labelling {SHEET} at http://127.0.0.1:{PORT}", flush=True); HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
