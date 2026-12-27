# Framework LLM Agent (Đề tài 8)

Đồ án cuối kỳ môn **Phương pháp lập trình hướng đối tượng (Python)** – HK1 2026–2027.

Framework LLM Agent mini theo kiến trúc hướng đối tượng thuần Python (chỉ dùng thư viện chuẩn cho phần lõi), hỗ trợ vòng lặp suy luận ReAct, giao diện LLM thống nhất (`Protocol` + `FakeLLM` chạy offline 100%), hệ thống công cụ đa hình (`ABC` + `ToolRegistry`), bộ nhớ hội thoại (`ConversationMemory`) và cây ngoại lệ riêng.

## Thành viên nhóm

| Thành viên | Vai trò chính | Module phụ trách trong `src/llm_agent/` |
| :--- | :--- | :--- |
| **Huy (TV1)** | Data Models (`Message`, `LLMResponse`), Core LLM (`LLMClient` Protocol, `FakeLLM`, `RealLLM`), `Memory` | `models.py`, `llm.py`, `memory.py` |
| **Thiên (TV2)** | Hệ thống `Tools` (`BaseTool` ABC, kế thừa 2 cấp, `ToolRegistry`), `Exceptions`, `Mixins`, `Trace` | `exceptions.py`, `tools.py` *(Mốc 2: `mixins.py`, `trace.py`)* |
| **Nguyên (TV3)** | Lõi `Agent`, `PlanningStrategy` (`ReAct`, `Plan-and-Execute`), `Multi-Agent`, CLI | `strategies.py`, `agent.py`, `cli.py` *(Mốc 2: `multi_agent.py`)* |

Nhật ký sử dụng công cụ AI của nhóm: [docs/ai_usage_log.md](docs/ai_usage_log.md).

## Cấu trúc thư mục

```text
.
├── pyproject.toml              # Cấu hình package, Ruff, mypy --strict, pytest
├── README.md                   # Hướng dẫn cài đặt, chạy demo và kiểm tra
├── docs/                       # Đề xuất, ClassDiagram, báo cáo, checklist, nhật ký AI
├── src/llm_agent/
│   ├── __init__.py
│   ├── exceptions.py           # Cây exception (LLMAgentError -> LLMError, AgentError, ToolError)
│   ├── models.py               # Message, LLMResponse (@dataclass(frozen=True))
│   ├── llm.py                  # LLMClient (Protocol), FakeLLM (offline JSON script)
│   ├── memory.py               # ConversationMemory (container + defensive copy)
│   ├── tools.py                # BaseTool (ABC), Calculator, LocalDataTool, LookupTool, ToolRegistry
│   ├── strategies.py           # PlanningStrategy (ABC), ReActStrategy
│   ├── agent.py                # Lớp Agent điều phối LLM, Memory, Tools và Strategy
│   └── cli.py                  # Điểm vào dòng lệnh (if __name__ == "__main__":)
├── tests/                      # Unit test & integration test (pytest, 100% offline)
└── data/                       # Dữ liệu mẫu & cấu hình tool (JSON/TXT)
```

## Cài đặt môi trường (Python >= 3.12)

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

## Cách chạy chương trình (Demo Mốc 1 — Offline 100%)

Sau khi kích hoạt `.venv`, chạy demo vòng lặp `Agent` (`ReActStrategy` + `FakeLLM` + `Calculator` + `ConversationMemory`) bằng lệnh:

```bash
python -m llm_agent.cli
```

Hoặc truyền câu hỏi tùy chọn qua tham số `--task`:

```bash
python -m llm_agent.cli --task "Tinh 100 * 1.1"
```

Kết quả minh họa trên terminal:

```text
[Step 1] Thought: I need to calculate 100 * 1.1.
  -> Action: calculator({'expression': '100 * 1.1'})
[Step 2] Thought: The calculation is completed.
  -> Final: 110.0
Answer: 110.0
```

## Lệnh kiểm tra chất lượng mã nguồn

Mọi nhánh tính năng trước khi mở PR và trước khi đóng gói nộp mốc đều phải pass sạch 3 lệnh sau:

```bash
ruff check .
mypy --strict src
pytest
```

Kiểm tra độ phủ kiểm thử (Mốc 2 yêu cầu coverage >= 70%):

```bash
pytest --cov=src --cov-report=term-missing
```

## Quy ước làm việc Git

1. Mỗi đầu việc tạo 1 nhánh riêng theo tên quy ước (ví dụ `feat/huy-llm-core`, `feat/thien-exceptions`, `feat/nguyen-agent-m1`).
2. Mỗi thành viên commit đều đặn bằng tài khoản Git của chính mình; không commit `.venv/`, `__pycache__/`, `.env` hay API key.
3. Khi sử dụng công cụ AI để hỏi khái niệm, review code hoặc gợi ý test case, ghi lại ngay vào [docs/ai_usage_log.md](docs/ai_usage_log.md).
