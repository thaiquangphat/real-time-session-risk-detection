
.PHONY: build train prepare-model monitor-up monitor-down stream test down clean help

DOCKER ?= $(shell \
	if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then \
		echo docker; \
	elif command -v docker.exe >/dev/null 2>&1 && docker.exe info >/dev/null 2>&1; then \
		echo docker.exe; \
	else \
		echo docker; \
	fi)

build:
	@echo "Using Docker CLI: $(DOCKER)"
	$(DOCKER) compose build pipeline

train: build
	$(DOCKER) compose run --rm --no-deps pipeline python -m src.train

prepare-model: build
	$(DOCKER) compose run --rm --no-deps pipeline python -m src.export_model

monitor-up:
	$(DOCKER) compose up -d prometheus loki grafana
	$(DOCKER) compose restart grafana prometheus
	@echo "Grafana:    http://localhost:3000"
	@echo "Prometheus: http://localhost:9090"
	@echo "Loki:      http://localhost:3100/ready"

monitor-down:
	$(DOCKER) compose stop grafana loki prometheus

# Run Kafka -> Spark -> SVM with monitoring enabled.
stream: prepare-model monitor-up
	@set -e; \
	$(DOCKER) compose up -d --wait kafka; \
	$(DOCKER) compose up -d --build --no-deps pipeline; \
	$(DOCKER) compose logs --follow --no-color pipeline; \
	pipeline_id=$$($(DOCKER) compose ps --all --quiet pipeline); \
	status=$$($(DOCKER) inspect --format='{{.State.ExitCode}}' "$$pipeline_id"); \
	$(DOCKER) compose stop kafka >/dev/null; \
	exit $$status

# Run unit and streaming-component integration tests.
test: build
	$(DOCKER) compose run --rm --no-deps pipeline python -m pytest -q

down:
	$(DOCKER) compose down --remove-orphans

clean:
	rm -rf outputs/streaming
	rm -f outputs/scored_sessions.csv outputs/dead_letter.csv outputs/stream_summary.json

help:
	@echo "make build          Build the application image"
	@echo "make train          Train RBF SVM"
	@echo "make prepare-model  Validate the trained model bundle"
	@echo "make monitor-up     Start Grafana, Prometheus, and Loki"
	@echo "make monitor-down   Stop monitoring services"
	@echo "make stream         Run Kafka -> Spark -> SVM"
	@echo "make test           Run tests"
	@echo "make down           Stop all Compose services"
	@echo "make clean          Remove generated streaming outputs"
