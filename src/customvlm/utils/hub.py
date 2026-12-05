"""Save a trained projector to a Hugging Face model repo, and load it back (both optional).

Every trained pair gets its own repo named `<user>/<vision>-<language>-tpu`, for example
`your-username/clip-gpt2-tpu`. The repo holds only the weights: the latest checkpoint and a small
`training_config.json`. This module only needs `huggingface_hub`, so it never imports JAX (and never
opens the TPU). The token comes from the `HF_TOKEN` environment variable, which the notebook fills from
your Colab secret (a public repo can be downloaded without one).
"""

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

USER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-_]*$")
REPO_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[\w.\-]+$")
PAIR_RE = re.compile(r"^[a-z0-9]+_[a-z0-9]+$")  # e.g. clip_gpt2
CHECKPOINT_RE = re.compile(r"^checkpoint_(\d+)\.msgpack$")

NO_TOKEN = (
    "No Hugging Face token found. Create a token with write access at https://huggingface.co/settings/tokens, "
    "add it in Colab as a secret named HF_TOKEN (key icon on the left, with Notebook access on), "
    "then run the token cell again."
)
NO_WRITE_ACCESS = (
    "Hugging Face refused the upload. The HF_TOKEN needs write access: create a token with the Write role "
    "(or a fine-grained token that can write to your repos) at https://huggingface.co/settings/tokens, "
    "update the Colab secret, and run the token cell again. Also check that the repo name starts with your "
    "own username."
)
NO_READ_ACCESS = (
    "Hugging Face refused the download. If the repo is private, add your token as the Colab secret HF_TOKEN "
    "(key icon on the left, with Notebook access on) and run the token cell again."
)


def pair_repo(user: str, vision: str, language: str) -> str:
    """The Hugging Face repo for one trained pair: `<user>/<vision>-<language>-tpu`."""
    if not USER_RE.match(user or ""):
        raise ValueError(f"'{user}' isn't a valid Hugging Face username.")
    return f"{user}/{vision}-{language}-tpu"


def latest_checkpoint(folder) -> Path | None:
    """The checkpoint file with the highest step in `folder`, or None."""
    best, best_step = None, -1
    folder = Path(folder)
    if folder.is_dir():
        for path in folder.iterdir():
            m = CHECKPOINT_RE.match(path.name)
            if m and int(m.group(1)) > best_step:
                best, best_step = path, int(m.group(1))
    return best


def upload_checkpoint(checkpoint_dir, repo_id: str, private: bool = True, info: dict | None = None, token: str | None = None) -> str:
    """Uploads the latest checkpoint in `checkpoint_dir` to the root of the repo `repo_id`.

    Creates the repo if it doesn't exist (private by default). Returns the repo's URL.
    """
    if not REPO_RE.match(repo_id or ""):
        raise ValueError(f"'{repo_id}' isn't a valid repo name. Use the form your-username/repo-name.")
    token = token or os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(NO_TOKEN)
    latest = latest_checkpoint(checkpoint_dir)
    if latest is None:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_dir}. Run the Train cell first.")
    step = int(CHECKPOINT_RE.match(latest.name).group(1))

    from huggingface_hub import HfApi
    from huggingface_hub.utils import HfHubHTTPError

    api = HfApi(token=token)
    try:
        api.create_repo(repo_id, private=private, exist_ok=True)
        # Upload from a temporary folder so the local checkpoint folder isn't modified.
        with tempfile.TemporaryDirectory() as staging:
            shutil.copy2(latest, Path(staging) / latest.name)
            (Path(staging) / "training_config.json").write_text(
                json.dumps({**(info or {}), "step": step}, indent=2, default=str), encoding="utf-8"
            )
            api.upload_folder(
                folder_path=staging,
                repo_id=repo_id,
                commit_message=f"Add weights (step {step})",
            )
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise PermissionError(_why_upload_refused(token, repo_id, exc)) from None
        raise
    return f"https://huggingface.co/{repo_id}"


def _why_upload_refused(token: str, repo_id: str, exc: Exception) -> str:
    """Works out why Hugging Face refused an upload, so the error names the actual cause."""
    namespace = repo_id.split("/")[0]
    try:
        from huggingface_hub import HfApi

        who = HfApi(token=token).whoami()
    except Exception:
        return "Hugging Face does not accept this token (invalid or expired). Create a new token with the Write role, update the Colab secret and run the token cell again."

    owner = who.get("name")
    orgs = [o.get("name") for o in who.get("orgs") or []]
    if namespace != owner and namespace not in orgs:
        return (
            f"The repo name starts with '{namespace}', but this token belongs to '{owner}'. "
            f"Set HF_USER to '{owner}' in the configuration cell and run the upload again."
        )
    access = (who.get("auth") or {}).get("accessToken") or {}
    if access.get("fineGrained"):
        return (
            "This is a fine-grained token without enough permission. In the token's settings, under your own "
            "namespace, tick 'Write access to contents/settings of all repos' and 'Create new repos'. "
            "Or use a token with the plain Write role."
        )
    if access.get("role") and access.get("role") != "write":
        return f"This token has the '{access.get('role')}' role. Create one with the Write role, update the Colab secret and run the token cell again."
    return f"{NO_WRITE_ACCESS} Hugging Face said: {str(exc).splitlines()[0] if str(exc) else exc}"


def download_checkpoint(repo_id: str, pair: str, dest_root: str = "checkpoints", token: str | None = None) -> str:
    """Downloads the repo `repo_id` into `dest_root/<pair>` and returns that folder.

    `pair` is `<vision>_<language>`, such as `clip_gpt2`, the folder name the rest of the code expects.
    The token is only needed for a private repo.
    """
    if not REPO_RE.match(repo_id or ""):
        raise ValueError(f"'{repo_id}' isn't a valid repo name. Use the form your-username/repo-name.")
    if not PAIR_RE.match(pair or ""):
        raise ValueError(f"'{pair}' isn't a valid model pair. It should look like clip_gpt2.")
    token = token or os.environ.get("HF_TOKEN") or None

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError

    folder = Path(dest_root) / pair
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(folder), token=token)
    except RepositoryNotFoundError:
        raise FileNotFoundError(
            f"Couldn't find the repo '{repo_id}'. Check the username and that this pair has been trained and "
            "uploaded. If the repo is private, add your token as the Colab secret HF_TOKEN and run the token cell again."
        ) from None
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise PermissionError(NO_READ_ACCESS) from None
        raise

    if latest_checkpoint(folder) is None:
        raise FileNotFoundError(f"'{repo_id}' has no checkpoint (a file like checkpoint_100.msgpack). It has no trained weights yet.")
    return str(folder)
