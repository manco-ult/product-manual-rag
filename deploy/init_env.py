"""Create matching development settings for a fresh clone, without overwriting files."""
import os
from pathlib import Path
import secrets

HERE = Path(__file__).resolve().parent


def render(example: Path, values: dict[str, str]) -> str:
    lines = []
    for line in example.read_text(encoding="utf-8").splitlines():
        key, sep, _ = line.partition("=")
        if sep and key in values:
            line = f"{key}={values[key]}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def main():
    os.umask(0o077)
    template = HERE / ".env.example"
    cfg = dict(line.split("=", 1) for line in template.read_text(encoding="utf-8").splitlines()
               if "=" in line and not line.startswith("#"))
    for key in ("MILVUS_MINIO_PASSWORD", "MINIO_SECRET_KEY", "MONGO_PASSWORD"):
        cfg[key] = secrets.token_hex(24)

    try:
        with (HERE / ".env").open("x", encoding="utf-8") as out:
            out.write(render(template, cfg))
    except FileExistsError:
        raise SystemExit("deploy/.env 已存在。已保留原配置，请按 deploy/README.md 核对连接参数。")

    app = HERE.parent / "knowledge"
    values = {
        "MILVUS_URL": f"http://127.0.0.1:{cfg['MILVUS_PORT']}",
        "MINIO_ENDPOINT": f"127.0.0.1:{cfg['MINIO_PORT']}",
        "MINIO_ACCESS_KEY": cfg["MINIO_ACCESS_KEY"],
        "MINIO_SECRET_KEY": cfg["MINIO_SECRET_KEY"],
        "MONGO_URL": (f"mongodb://{cfg['MONGO_USER']}:{cfg['MONGO_PASSWORD']}"
                      f"@127.0.0.1:{cfg['MONGO_PORT']}/?authSource=admin"),
    }
    try:
        with (app / ".env").open("x", encoding="utf-8") as out:
            out.write(render(app / ".env.example", values))
    except FileExistsError:
        print("已生成 deploy/.env。保留已有 knowledge/.env，请按 deploy/README.md 同步连接参数。")
    else:
        print("已生成两份本地配置。请在 knowledge/.env 中补充模型密钥和权重路径。")


if __name__ == "__main__":
    main()
