.PHONY: build train prepare-model monitor-up monitor-down stream test down clean help

build:
	docker compose build pipeline

# Retrain the RBF SVM; all learned preprocessing and PCA are fitted inside CV folds.
train: build
	docker compose run --rm --no-deps pipeline python -m src.train

# Validate the trained inference bundle without refitting anything.
prepare-model: build
	docker compose run --rm --no-deps pipeline python -m src.export_model

# Start the monitoring stack. Its data volumes survive pipeline replays.
monitor-up:
	docker compose up -d prometheus grafana
	@echo "Grafana:    http://localhost:3000 (admin / admin by default)"
	@echo "Prometheus: http://localhost:9090"

monitor-down:
	docker compose stop grafana prometheus

# Start monitoring, run Kafka + the one-shot pipeline, and leave Grafana/Prometheus up.
stream: prepare-model monitor-up
	@set -e; \
	docker compose up -d --wait kafka; \
	docker compose up -d --build --no-deps pipeline; \
	docker compose logs --follow --no-color pipeline; \
	pipeline_id=$$(docker compose ps --all --quiet pipeline); \
	status=$$(docker inspect --format='{{.State.ExitCode}}' "$$pipeline_id"); \
	docker compose stop kafka >/dev/null; \
	exit $$status

# Run unit and streaming-component integration tests.
test: build
	docker compose run --rm --no-deps pipeline python -m pytest -q

down:
	docker compose down --remove-orphans

clean:
	rm -rf outputs/streaming
	rm -f outputs/scored_sessions.csv outputs/dead_letter.csv outputs/stream_summary.json

help:
	@echo "make build          Build the pinned Python/Spark application image"
	@echo "make train          Train RBF SVM with fold-local preprocessing and PCA"
	@echo "make prepare-model  Validate the trained inference bundle"
	@echo "make monitor-up     Start Prometheus and Grafana dashboards"
	@echo "make monitor-down   Stop Grafana and Prometheus (keep stored metrics)"
	@echo "make stream         Run Kafka -> Spark -> RBF SVM with monitoring enabled"
	@echo "make test           Run unit and streaming-component integration tests"
	@echo "make down           Stop all Compose services"
	@echo "make clean          Remove generated streaming outputs"
