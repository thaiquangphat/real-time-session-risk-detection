.PHONY: build train prepare-model stream test down clean help

build:
	docker compose build pipeline

# Retrain the RBF SVM; all learned preprocessing and PCA are fitted inside CV folds.
train: build
	docker compose run --rm --no-deps pipeline python -m src.train

# Validate the committed/generated inference artifact without refitting anything.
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
	@echo "make build          Build the pinned Python/Spark application image"
	@echo "make train          Train RBF SVM with fold-local preprocessing and PCA"
	@echo "make prepare-model  Validate the trained inference bundle"
	@echo "make stream         Run Kafka -> Spark -> RBF SVM replay"
	@echo "make test           Run unit and streaming-component integration tests"
	@echo "make down           Stop Compose services"
	@echo "make clean          Remove generated streaming outputs"
