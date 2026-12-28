"""Build a private, portable notebook with only explicitly listed project inputs."""
from pathlib import Path
import base64, hashlib, io, zipfile, textwrap
import nbformat as nb

root = Path(__file__).resolve().parents[1]
paths = ["src/sandarbh/*.py", "scripts/build_synthetic_corpus.py", "scripts/build_challenge.py",
         "scripts/ingest_folder.py", "tests/test*.py", "eval.py", "app.py", "requirements*.txt",
         "data/synthetic_corpus/ground_truth.json", "data/synthetic_corpus/images/*.png",
         "outputs/cache/pages_synthetic.jsonl", "outputs/cache/recorded_pages.json",
         "outputs/cache/patram_responses.jsonl"]
import sys
if "--v7" in sys.argv:
    paths = [p for p in paths if not p.startswith("data/synthetic_corpus/")]
buf = io.BytesIO()
with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as archive:
    for pattern in paths:
        for file in sorted(root.glob(pattern)):
            if file.name != "test_audit_v8.py":  # offline development audit only
                archive.write(file,file.relative_to(root).as_posix())
payload = buf.getvalue()
cells = []
def md(s):
    cells.append(nb.v4.new_markdown_cell(s))
def code(s):
    cells.append(nb.v4.new_code_cell(textwrap.dedent(s).strip()))

md("""# Sandarbh · Patram 1.5 evaluation
**Track 2 | Read, then retrieve**  
Choose GPU T4 ×2 if available, enable Internet and grant access to the Kaggle secret `HF_TOKEN` after accepting the Patram model terms. Run all cells. No Git checkout, attached dataset or fine-tuning required. The bundled source and synthetic demo are embedded below.

The default runs live QA on the original 20 questions and retrieval on 200 new templated questions. Set FULL_STRESS_QA for a substantially longer generation run. Set LIVE=False for offline validation with preinstalled base dependencies. Keep this notebook private until you review the output.""")
code("""
LIVE = True
FULL_STRESS_QA = False
EXTERNAL = False  # optional ViDoRe retrieval on 40 distinct pages
INSTALL = True
from pathlib import Path
import base64, hashlib, io, os, sys, subprocess, zipfile, json, shutil
WORK = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path.cwd()
ROOT = WORK / 'sandarbh_v4'
ROOT.mkdir(exist_ok=True)
def run(*args):
    subprocess.run([sys.executable, *map(str,args)], cwd=ROOT, check=True)
""")
md("### Restore the embedded project\nThe collapsed cell contains the compressed source, original test pages and historical recordings. It checks the bundle before extraction.")
code("payload = base64.b64decode('''\n" + '\n'.join(textwrap.wrap(base64.b64encode(payload).decode(), 160)) + "\n''')\nassert hashlib.sha256(payload).hexdigest() == " + repr(hashlib.sha256(payload).hexdigest()) + "\nwith zipfile.ZipFile(io.BytesIO(payload)) as z:\n    z.extractall(ROOT)\nprint('Project ready', ROOT)")
cells[-1].metadata["jupyter"] = {"source_hidden": True}
md("### Setup and regression checks")
code("""
if INSTALL:
    deps = ['-r','requirements.txt']
    if LIVE:
        deps += ['-r','requirements-gpu.txt','transformers==4.57.3','sentence-transformers>=3,<6']
    run('-m','pip','install','-q',*deps)
run('-m','unittest','discover','-s','tests','-v')
run('scripts/build_challenge.py')
run('eval.py','--backend','cache')
run('eval.py','--backend','cache','--retrieval_only','--force_dense_fallback',
    '--variants','ablation_bm25_only','b3_sandarbh','b5_adaptive')
""")
md("### Live model access and GPU check\nAll model processes run separately from this notebook kernel. No secret is written to the output.")
code("""
if LIVE:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    run('-c', '''import torch,os
from huggingface_hub import hf_hub_download
assert torch.cuda.is_available(), "Enable a GPU first"
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
hf_hub_download("bharatgenai/Patram1.5-7B","config.json",token=os.environ["HF_TOKEN"])''')
""")
md("### Fresh synthetic evaluation\nB1 uses dense retrieval, B3 uses hybrid search, and B5 routes exact codes and pump capacities to BM25. The live runs use separate output folders. Repeating a cell resumes from cached model calls. Use a new RUN folder for cold timings.")
code("""
RUN = 'gpu_v4'
def evaluate(label, options, variants):
    folder = Path('outputs') / RUN / label
    run('eval.py','--backend','hf','--out_dir',folder,*options,'--variants',*variants)
    report = next((ROOT/folder).rglob('eval_results_*.json'))
    rows = json.loads(report.read_text())['results']
    for row in rows:
        print(row['variant'],row['retrieval_backend'],len(row['failures']),'flagged cases')
        if row['retrieval_backend'] == 'char_ngram_fallback':
            raise RuntimeError('BGE did not load. Check model downloads before reporting dense results.')
variants = ['b1_patram_dense','ablation_bm25_only','b3_sandarbh','b5_adaptive']
if LIVE:
    evaluate('original',['--dataset','synthetic'],['b0_naive_text']+variants)
""")
md("""### New challenge set and optional public benchmark
20 fictional tender pairs, 40 English pages, 200 templated questions including 40 Hindi queries and 20 traps. Ten pages are degraded. This measures cross-language retrieval, not Hindi OCR. Reference answers in this set are compact facts, so interpret token F1 cautiously. No test examples are used for training. The external run is retrieval only.""")
code("""
if LIVE:
    evaluate('challenge',['--dataset','synthetic','--corpus_dir','data/challenge'] +
             ([] if FULL_STRESS_QA else ['--retrieval_only']),variants)
    if EXTERNAL:
        evaluate('vidore',['--dataset','vidore','--vidore_limit','40','--retrieval_only'],variants)
""")
md("### Export results\nDownload sandarbh_results.zip from Kaggle Output. It contains per-question evidence, reports and synthetic model outputs. Review the errors before publishing claims.")
code("""
os.environ.pop('HF_TOKEN',None)
out = WORK/'sandarbh_results.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as archive:
    for folder in [ROOT/'outputs'/RUN, ROOT/'outputs/runs_tmp', ROOT/'data/challenge']:
        for p in folder.rglob('*'):
            if p.is_file() and 'vidore_images' not in p.parts:
                archive.write(p,p.relative_to(ROOT))
    archive.writestr('environment.txt',subprocess.check_output([sys.executable,'-m','pip','list','--format=freeze']))
print(out, out.stat().st_size, 'bytes')
""")
book = nb.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Python 3","name":"python3","language":"python"}})
nb.validate(book)
for cell in cells:
    if cell.cell_type=="code":
        compile(cell.source,"kaggle","exec")
dest=root/"notebooks/Sandarbh_Kaggle_v4.ipynb"
import sys
if any(x in sys.argv for x in ("--v5","--v6","--v7")):
    dest = root/"notebooks/Sandarbh_Kaggle_v5.ipynb"
    cells = book.cells
    cells[0].source = """# Sandarbh v5 · verified evidence
Select a GPU, enable Internet and grant HF_TOKEN access in Kaggle Secrets after obtaining Patram access.
Run all for original QA, 200 challenge questions and external retrieval. This can take several sessions.
For a shorter run set FULL_STRESS_QA and EXTERNAL to False. Preserve the working directory to reuse model calls.
Use a fresh RUN tag for cold benchmarks. QUANT may be auto, none or 4bit. Use none only with sufficient VRAM."""
    cells[1].source = cells[1].source.replace("= False", "= True").replace("40 distinct", "100 distinct").replace("sandarbh_v4","sandarbh_v5") + """
QUANT = 'auto'
TAG = 'first'
"""
    cells[9].source = cells[9].source.replace("'gpu_v4'", "f'gpu_v5_{QUANT}_{TAG}'").replace(
        "'--out_dir',folder", "'--quantization',QUANT,'--out_dir',folder").replace(
        "next((ROOT/folder).rglob('eval_results_*.json'))",
        "(ROOT/folder/('runs_tmp/retrieval' if '--retrieval_only' in options else '.')/('eval_results_vidore.json' if 'vidore' in options else 'eval_results_synthetic.json'))").replace(
        "'b5_adaptive']", "'b5_adaptive','b6_verified']")
    cells[5].source = cells[5].source.replace("'b5_adaptive']", "'b5_adaptive','b6_verified']")
    cells[10].source = cells[10].source.replace("optional public benchmark","public benchmark")
    cells[11].source = cells[11].source.replace("'40'", "'100'")
    cells[12].source = "### Download sandarbh_v5_results.zip from Kaggle Output before ending the session."
    cells[13].source = cells[13].source.replace("sandarbh_results.zip","sandarbh_v5_results.zip")
    for cell in cells:
        if cell.cell_type == "code":
            compile(cell.source, "v5", "exec")
    nb.validate(book)
if "--v6" in sys.argv or "--v7" in sys.argv:
    dest = root/"notebooks/Sandarbh_Kaggle_v6.ipynb"
    for cell in cells:
        cell.source = cell.source.replace("v5","v6").replace("'b6_verified']", "'b6_verified','b7_scoped']") if cell is not cells[3] else cell.source
        if cell.cell_type=="code":
            compile(cell.source,"v6","exec")
    nb.validate(book)
if "--v7" in sys.argv:
    dest=root/"notebooks/Sandarbh_Kaggle_v7.ipynb"
    for i,cell in enumerate(cells):
        if i!=3:
            cell.source=cell.source.replace("v6","v7")
    cells[0].source+="\nThis build adds deadline checks and amendment ordering. Use a new run directory for fresh measurements."
    nb.validate(book)
    dest = dest.with_name("Sandarbh_Kaggle_v7_fixed.ipynb")
    corpus_zip = root / "notebooks" / "sandarbh_original_corpus.zip"
    with zipfile.ZipFile(corpus_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((root / "data/synthetic_corpus").rglob("*")):
            if p.is_file() and (p.suffix == ".png" or p.name == "ground_truth.json"):
                z.write(p, p.relative_to(root).as_posix())
    cells[0].source += "\nAttach the private dataset containing sandarbh_original_corpus.zip before running. The exact original corpus is required for recorded-query replay."
    cells[2].source = "### Restore project and original corpus\nAttach sandarbh_original_corpus.zip as a private Kaggle input dataset. Original image hashes are checked before replay."
    cells[3].source += "\n" + textwrap.dedent("""
        expected = json.loads((ROOT/'outputs/cache/recorded_pages.json').read_text(encoding='utf8'))['files']
        def valid_corpus():
            return (ROOT/'data/synthetic_corpus/ground_truth.json').is_file() and all(
                (ROOT/p).is_file() and hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
                for p,h in expected.items() if p.endswith('.png'))
        if not valid_corpus():
            candidates = [WORK/'sandarbh_original_corpus.zip']
            inputs = Path('/kaggle/input')
            if inputs.exists():
                candidates.extend(inputs.rglob('sandarbh_original_corpus.zip'))
            source = next((p for p in candidates if p.is_file()), None)
            if source is not None:
                with zipfile.ZipFile(source) as z:
                    required = {'data/synthetic_corpus/ground_truth.json'} | {p for p in expected if p.endswith('.png')}
                    for name in required:
                        target = ROOT/name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(z.read(name))
            elif inputs.exists():
                for gt in inputs.rglob('ground_truth.json'):
                    if all((gt.parent/'images'/Path(p).name).is_file() for p in expected if p.endswith('.png')):
                        shutil.copytree(gt.parent, ROOT/'data/synthetic_corpus', dirs_exist_ok=True)
                        if valid_corpus():
                            break
        assert valid_corpus(), "Attach sandarbh_original_corpus.zip as a Kaggle input (or place it in the working directory)."
        print("Exact original corpus verified.")
    """).strip()
    cells[5].source = cells[5].source.replace("deps = ['-r','requirements.txt']", "deps = ['-r','requirements.txt','pillow>=10,<13']")
    nb.validate(book)
    if len(nb.writes(book).encode("utf8")) >= 950000:
        raise ValueError("Kaggle source size limit")
nb.write(book,dest)
print(dest,dest.stat().st_size)

