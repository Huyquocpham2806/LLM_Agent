# Framework LLM Agent (Đề tài 8)

Đồ án cuối kỳ môn **Phương pháp lập trình hướng đối tượng (Python)** – HK1 2026–2027.

## Thành viên nhóm

| Thành viên | Vai trò chính | Module dự kiến trong `src/llm_agent/` |
| :--- | :--- | :--- |
| **Huy (TV1)** | Core LLM (`Protocol`, `FakeLLM`, `RealLLM`), Data Models, `Memory` | `models.py`, `llm.py`, `memory.py` |
| **Thiên (TV2)** | `Tools` (`ABC`, kế thừa 2 cấp, config), `Exceptions`, `Mixins`, `Trace` | `exceptions.py`, `mixins.py`, `tools.py`, `trace.py` |
| **Nguyên (TV3)** | Lõi `Agent`, `Strategy` (`ReAct`, `Plan-and-Execute`), `Multi-Agent`, CLI | `agent.py`, `strategies.py`, `multi_agent.py`, `cli.py` |

Nhật ký sử dụng công cụ AI của nhóm: [docs/ai_usage_log.md](docs/ai_usage_log.md).

## Cấu trúc thư mục

```text
.
├── pyproject.toml        # Cấu hình package, Ruff, mypy --strict, pytest
├── README.md             # Hướng dẫn cài đặt, kiểm tra và chạy demo
├── docs/                 # Mô tả, phân công, đề xuất, ClassDiagram, báo cáo, nhật ký AI
├── src/llm_agent/        # Mã nguồn chính của framework
├── tests/                # Unit test & integration test (pytest, chạy 100% offline)
└── data/                 # Dữ liệu mẫu & cấu hình tool (JSON/TXT)
```

## Cài đặt môi trường phát triển (Python >= 3.12)

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

### Windows (PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Lệnh kiểm tra bắt buộc trước khi mở PR

Mọi nhánh tính năng phải pass sạch 3 lệnh sau trước khi merge vào `main`:

```bash
ruff check .
mypy --strict src
pytest
```

Kiểm tra độ phủ test (Mốc 2 yêu cầu coverage >= 70%):

```bash
pytest --cov=src --cov-report=term-missing
```

## Quy ước làm việc Git

1. Mỗi đầu việc tạo 1 nhánh riêng theo tên quy ước (ví dụ `feat/huy-llm-core`, `feat/thien-exceptions`, `feat/nguyen-agent-core`).
2. Mỗi thành viên commit đều đặn bằng tài khoản Git của chính mình; không commit `.venv/`, `__pycache__/`, `.env` hay API key.
3. Khi sử dụng công cụ AI để hỏi khái niệm, review code hoặc gợi ý test case, ghi lại ngay vào [docs/ai_usage_log.md](docs/ai_usage_log.md).
