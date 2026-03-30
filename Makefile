.PHONY: dev backend frontend test install

# Start both backend and frontend for local development.
# Kills any stale processes on the ports first, then Ctrl+C cleanly stops both.
dev:
	@lsof -ti:8000 | xargs kill -9 2>/dev/null || true
	@lsof -ti:3000 | xargs kill -9 2>/dev/null || true
	@sleep 0.5
	@echo "Starting backend on :8000 and frontend on :3000..."
	@trap 'kill 0' INT TERM; \
		(cd backend && source .venv/bin/activate && uvicorn app.main:app --reload --port 8000) & \
		(cd frontend && npm run dev) & \
		wait

backend:
	cd backend && source .venv/bin/activate && uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

# Run all backend tests
test:
	cd backend && source .venv/bin/activate && python -m pytest tests/ -v

# Install all dependencies
install:
	cd backend && python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
	cd frontend && npm install
