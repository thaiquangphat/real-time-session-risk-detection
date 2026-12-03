.PHONY: build prepare-model stream test down clean help

build:
	docker compose build pipeline

prepare-model: build
	docker compose run --rm --no-deps pipeline python -m src.export_model

stream: prepare-model
	@set -e; \
	docker compose down --remove-orphans; \
	status=0; \
	docker compose up --build --abort-on-container-exit --exit-code-from pipeline || status=$$?; \
	docker compose down --remove-orphans; \
	exit $$status

test: build
	docker compose run --rm --no-deps pipeline python -m pytest -q

down:
	docker compose down --remove-orphans

clean:
	rm -rf outputs/streaming
	rm -f outputs/scored_sessions.csv outputs/dead_letter.csv outputs/stream_summary.json

help:
	@echo "make build          Build the Python/Spark application image"
	@echo "make prepare-model  Package the existing RBF SVM with its fitted preprocessing"
	@echo "make stream         Start Kafka, replay the CSV, score with Spark, and stop"
	@echo "make test           Run the preprocessing and streaming unit tests"
	@echo "make down           Stop Compose services"
	@echo "make clean          Remove generated streaming outputs"
