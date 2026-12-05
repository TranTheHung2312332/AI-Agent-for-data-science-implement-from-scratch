# AI Agent for data science, implement from scratch

## Jupyter runtime core

Dùng Python 3.12. Cài `requirements.txt` vào venv của dự án và mở JupyterLab trên
loopback với xác thực token. Chạy từ thư mục gốc của repo.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab --no-browser --ip=127.0.0.1 --port=8888
```

Ở terminal WSL thứ hai, kích hoạt cùng venv, nhập token mà server cấp rồi chạy
smoke. Có thể dùng `.env` theo `.env.example` để cấu hình địa chỉ và token.

```bash
read -rs DSA_JUPYTER_TOKEN
export DSA_JUPYTER_TOKEN
python -m src.main smoke
unset DSA_JUPYTER_TOKEN
```

Smoke kiểm tra kết nối có xác thực, tạo một kernel Python, chạy `print(1 + 1)` và
dọn đúng kernel đó. `python -m src.main` vẫn chạy smoke và có thể lấy token từ
Jupyter local cổng 8888 chạy dưới cùng tài khoản. Giới hạn output tối thiểu là
2 byte để biểu diễn danh sách JSON rỗng.

Jupyter local chạy code với quyền tài khoản hiện tại. Chỉ chạy code đáng tin cậy.
Một lần thực thi bị timeout hoặc mất kết nối sau dispatch có thể đã thay đổi trạng
thái kernel. Kernel phải được khởi động lại trước khi dùng tiếp.

## Workspace và notebook

Tạo workspace offline từ thư mục gốc của repo. Backend ghi metadata vào `control/`
và Jupyter dùng `runtime/` làm thư mục gốc. Sao chép `Project ID` và `Runtime root`
từ kết quả của lệnh `init` để cấu hình hai terminal.

```bash
python -m src.main init --name demo
python -m jupyterlab --no-browser --ip=127.0.0.1 --port=8889 --ServerApp.port_retries=0 --ServerApp.root_dir='<Runtime root>'
```

Sau khi thiết lập `DSA_JUPYTER_TOKEN`, xác nhận mapping trước khi thao tác notebook.

```bash
export DSA_JUPYTER_URL=http://127.0.0.1:8889
python -m src.main smoke --project '<Project ID>'
```

`WorkspaceManager` cung cấp danh sách project, nhập dataset cục bộ vào `data/raw/`
và ghi SHA-256 cho từng dataset. `NotebookManager` dùng Jupyter Contents API để tạo
`.ipynb`, chỉnh sửa cell theo ID và lưu output. Ví dụ dùng API từ Python:

```python
import asyncio
from uuid import UUID

from src.config import load_settings
from src.execution.jupyter import JupyterClient
from src.execution.notebook import NotebookManager
from src.schemas.notebook import CellType
from src.workspace.manager import WorkspaceManager


async def create_notebook(project_id: UUID) -> None:
    settings = load_settings()
    if settings.jupyter_token is None:
        raise ValueError("Cần thiết lập DSA_JUPYTER_TOKEN")
    workspace = WorkspaceManager(settings.workspace_root)
    async with JupyterClient(
        base_url=settings.jupyter_url,
        token=settings.jupyter_token,
        http_timeout=settings.http_timeout_seconds,
        max_ws_message_bytes=settings.max_ws_message_bytes,
    ) as client:
        notebooks = NotebookManager(client, workspace, max_notebook_bytes=settings.max_notebook_bytes)
        notebook = await notebooks.create(project_id, "notebooks/hello.ipynb")
        await notebooks.add_cell(
            project_id, notebook.id, cell_type=CellType.CODE, source="print('Hello')",
            expected_revision=notebook.revision,
        )
        print(notebook.id, notebook.path)


asyncio.run(create_notebook(UUID("<Project ID>")))
```

Mở `notebooks/hello.ipynb` trong JupyterLab sau khi backend lưu xong. Chỉ một bên
chỉnh sửa notebook tại một thời điểm. Revision phát hiện thay đổi giữa lần đọc và
lần lưu trong phạm vi Contents API, còn việc kiểm tra và ghi không diễn ra nguyên tử.

## Kiểm thử

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -m 'not integration'
```

Để chạy `python -m pytest -m integration`, cấu hình `DSA_TEST_JUPYTER_URL`,
`DSA_TEST_JUPYTER_TOKEN` và `DSA_TEST_RUNTIME_ROOT` cho một Jupyter Server thử nghiệm
có kernel `python3` và thư mục gốc dành riêng. Bộ kiểm thử chỉ tạo và dọn các
kernel mà nó sở hữu.

Các integration test Workspace/Notebook cần thêm `DSA_TEST_WORKSPACE_ROOT` và
`DSA_TEST_PROJECT_ID` cho project thử nghiệm có `runtime/` khớp root của server.
Đặt `DSA_TEST_JUPYTERLAB=1` để kiểm tra route JupyterLab của notebook đã lưu.
