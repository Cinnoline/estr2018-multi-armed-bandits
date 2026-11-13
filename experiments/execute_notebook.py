"""Execute a notebook in a fresh Jupyter kernel, retaining rich outputs.

Uses jupyter_client directly so validation does not require a web server.
"""
import os
import sys
import time
from pathlib import Path
import nbformat
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "notebooks/experiments.ipynb"
notebook = nbformat.read(path, as_version=4)
km = KernelManager(kernel_name="python3")
env = dict(os.environ, MPLCONFIGDIR="/tmp/mab_notebook_matplotlib", MPLBACKEND="Agg")
km.start_kernel(cwd=str(ROOT), env=env)
client = km.client()
client.start_channels()
try:
    client.wait_for_ready(timeout=60)
    info_id = client.kernel_info()
    while True:
        info = client.get_shell_msg(timeout=60)
        if info['parent_header'].get('msg_id') == info_id:
            notebook.metadata.language_info = info['content']['language_info']
            break
    count = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        msg_id = client.execute(cell.source, stop_on_error=True)
        cell.outputs = []
        while True:
            msg = client.get_iopub_msg(timeout=300)
            if msg["parent_header"].get("msg_id") != msg_id:
                continue
            content = msg["content"]; kind = msg["msg_type"]
            if kind == "status" and content["execution_state"] == "idle":
                break
            if kind == "execute_input":
                cell.execution_count = content["execution_count"]
            elif kind == "stream":
                cell.outputs.append(nbformat.v4.new_output("stream", name=content["name"], text=content["text"]))
            elif kind in {"display_data", "execute_result"}:
                fields = {"data": content["data"], "metadata": content["metadata"]}
                if kind == "execute_result":
                    fields["execution_count"] = content["execution_count"]
                cell.outputs.append(nbformat.v4.new_output(kind, **fields))
            elif kind == "error":
                raise RuntimeError("\n".join(content["traceback"]))
        print(f"Executed code cell {count}", flush=True)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Validated {count} code cells from a fresh kernel: {path}")
finally:
    client.stop_channels()
    km.shutdown_kernel(now=True)
