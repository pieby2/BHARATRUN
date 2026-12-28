# Google Colab CLI on Windows (BHARATRUN)

The official CLI currently supports Linux and macOS, not native Windows. Use WSL Ubuntu rather than an unofficial Windows fork. The coding session could not query WSL (`Wsl/E_ACCESSDENIED`); complete these steps in your normal Windows Terminal.

Official docs: https://github.com/googlecolab/google-colab-cli

## 1. Install and authenticate

In PowerShell, check `wsl --list --verbose`. If Ubuntu is not installed, run `wsl --install -d Ubuntu` in an administrator PowerShell; restart if prompted and complete Ubuntu's initial user setup.

Open Ubuntu and run:

```bash
sudo apt update
sudo apt install -y python3-venv
python3 -m venv ~/.venvs/bharatrun-colab
source ~/.venvs/bharatrun-colab/bin/activate
python -m pip install google-colab-cli
colab version
colab usage
```

Follow the Google authorization URL and enter the returned code in the same local terminal, not in chat. `colab usage` reports available compute units and current usage rate; it does not allocate a runtime. Keep OAuth credentials local.

## 2. Verify free GPU availability

Only continue using a confirmed free-tier account with no purchased compute units, or after receiving explicit approval for paid usage. T4 availability is not guaranteed. Do not purchase units, upgrade, use high-memory, or switch to a premium accelerator if T4 is unavailable.

```bash
cd /mnt/c/Users/prakh/Downloads/BHARATRUN-main/BHARATRUN-main
colab run --gpu T4 scripts/colab_gpu_smoke.py
```

This one-shot job creates a runtime, performs a small CUDA tensor test, and normally releases it on completion. If interrupted, check `colab sessions` and stop only the session you created. No model downloads or HF credentials are needed for the smoke test.

## 3. Run Sandarbh

The prepared `notebooks/Sandarbh_Colab_v4.ipynb` is derived from the original embedded Kaggle v4 snapshot, with a Colab working directory, secure HF token lookup, independent output directory, and Colab GPU metadata. The original notebook is unchanged.

For browser execution, upload the notebook at https://colab.research.google.com/, choose T4, create a private `HF_TOKEN` secret and grant notebook access after accepting the Patram model terms. Run all cells. The token is not printed. Download `/content/sandarbh_results.zip` from the Files sidebar.

For the CLI, authenticate first and confirm the same free-only conditions. A live CLI run requires a runtime-local `HF_TOKEN` (or working Colab Secrets access). If the secret API is unavailable in the remote CLI session, use the browser workflow rather than sending credentials through CLI history. No token is stored in the notebook. To run without a token for offline verification set `LIVE=False` first.

```bash
colab new -s sandarbh --gpu T4
colab exec -s sandarbh -f notebooks/Sandarbh_Colab_v4.ipynb
colab download -s sandarbh /content/sandarbh_results.zip ./sandarbh_results.zip
colab stop -s sandarbh
```

If a command fails, stop the named runtime manually to release resources. Avoid keeping it allocated unnecessarily. Full model inference requires gated HF access, internet, and sufficient GPU memory; a successful smoke test alone does not validate the full evaluation.
