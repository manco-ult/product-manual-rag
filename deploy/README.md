# 本地存储部署与恢复

这套 Docker Compose 配置启动 Milvus、etcd、两个 MinIO 和 MongoDB。导入与问答服务在宿主机运行，可直接使用本机的 BGE 权重和 GPU。适用于 Linux 或已启用 Docker Desktop 集成的 WSL，命令均从仓库根目录执行。

## 第一次启动

安装 Docker Compose v2 和 Python 3.11 后执行以下命令。初始化脚本仅使用 Python 标准库。

```bash
python3 deploy/init_env.py
docker compose --env-file deploy/.env -f deploy/compose.yaml up -d --wait
docker compose --env-file deploy/.env -f deploy/compose.yaml ps
```

脚本从 [部署配置示例](.env.example) 和 [应用配置示例](../knowledge/.env.example) 生成两份仅限本机使用的配置。三个密码独立随机生成。已有文件不会被覆盖。检查五个服务都为 `healthy` 后，按[主 README](../README.md#本地运行) 配置模型、启动应用并导入一份手册。首次导入会创建集合。

如果已有其他项目占用端口，先修改 `deploy/.env` 的宿主机端口，再同步修改 `knowledge/.env`。使用已有存储服务时可跳过部署，直接填写应用连接参数。

| 服务 | 宿主机默认端口 | Compose 命名卷 | 存储内容 |
| --- | --- | --- | --- |
| milvus | 19530 | `milvus-data` | Milvus 本地数据 |
| etcd | 仅容器网络 | `etcd-data` | 集合与索引元数据 |
| milvus-minio | 仅容器网络 | `milvus-minio-data` | Milvus 对象存储 |
| minio | 9000 | `manual-files` | 原始手册和插图 |
| mongo | 27017 | `mongo-data`、`mongo-config` | 会话历史和数据库配置 |

### 已有应用配置时如何对齐

下表中的尖括号代表 `deploy/.env` 对应字段的实际值。手动设置密码时建议使用 `openssl rand -hex 24`，避免在 MongoDB URI 中引入需要转义的字符。

| `knowledge/.env` 字段 | 填写内容 |
| --- | --- |
| `MILVUS_URL` | `http://127.0.0.1:<MILVUS_PORT>` |
| `MINIO_ENDPOINT` | `127.0.0.1:<MINIO_PORT>` |
| `MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY` | 与部署配置中的同名字段一致 |
| `MONGO_URL` | `mongodb://<MONGO_USER>:<MONGO_PASSWORD>@127.0.0.1:<MONGO_PORT>/?authSource=admin` |

`MILVUS_MINIO_USER` 和 `MILVUS_MINIO_PASSWORD` 只供 Milvus 内部使用。MongoDB 在初始化空卷时创建账号，修改环境变量不会更新已有账号的密码。

模板仅向宿主机回环地址发布三个端口，供单机开发使用。MongoDB 和手册 MinIO 使用本地管理员账号，Milvus 未启用用户认证。请勿直接暴露到公网。两份 `.env` 和备份文件应分开妥善保存，不要提交到 Git。

## 停止与重新启动

```bash
docker compose --env-file deploy/.env -f deploy/compose.yaml stop
docker compose --env-file deploy/.env -f deploy/compose.yaml up -d --wait
```

默认项目名为 `product-manual-rag`。Compose 会自动给卷名加项目名前缀。普通 `down` 会移除容器并保留命名卷，**请勿执行 `down -v` 或手动删除数据卷**。切换 Docker 上下文、修改项目名都会影响看到的卷。遇到空库时先核对这两项。已有其他部署的卷不会自动迁移到这里。

## 停机备份

先暂停导入和问答，确保没有写入中的任务。执行 `stop` 后确认数据库已正常退出，再打包六个卷。脚本会拒绝在项目运行时备份，也不会覆盖现有归档。归档工具使用独立的 `python:3.12-slim` 容器，首次执行可能拉取镜像。

```bash
docker compose --env-file deploy/.env -f deploy/compose.yaml stop
docker compose --env-file deploy/.env -f deploy/compose.yaml ps -a
mkdir -p "$HOME/manual-backups"
snapshot="$HOME/manual-backups/manual-$(date +%Y%m%d-%H%M%S).tar.gz"
bash deploy/volumes.sh backup "$snapshot"
sha256sum "$snapshot" > "$snapshot.sha256"
docker compose --env-file deploy/.env -f deploy/compose.yaml up -d --wait
```

归档包含数据库、原始文件和对话，未加密。另行保留相同版本的 Compose 文件、两份本地配置和模型信息。建议备份到 WSL 的 Linux 文件系统。

## 在空卷中恢复

只恢复可信来源的归档，使用原版本镜像和原密码。下面用新的项目名隔离原卷。若沿用原端口，先停掉原项目。将 `snapshot` 设置为实际归档路径。

```bash
snapshot="$HOME/manual-backups/manual-YYYYMMDD-HHMMSS.tar.gz"
sha256sum -c "$snapshot.sha256"
export COMPOSE_PROJECT_NAME=manual-restore
bash deploy/volumes.sh restore "$snapshot"
docker compose --env-file deploy/.env -f deploy/compose.yaml up -d --wait
docker compose --env-file deploy/.env -f deploy/compose.yaml ps
```

脚本遇到任一非空目标卷即停止。启动后用已导入型号提问，确认能检索手册、查看原图和读取历史。继续使用恢复后的数据时保留该项目名。切回原项目时先停止恢复项目，再执行 `unset COMPOSE_PROJECT_NAME` 并启动原项目。

## 验证记录

本地使用独立的 Compose 项目写入一条 1024 维稠密向量和稀疏向量记录、一张手册示例图片及一条 MongoDB 会话。分别在移除并重建容器后、从备份恢复到另一组空卷后验证，混合检索首条结果和会话内容均一致，图片逐字节比对通过。测试还覆盖了运行中拒绝备份、非空卷拒绝恢复。该检查只验证单机存储流程。
