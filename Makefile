# Developer shortcuts; the same commands CI runs (docs/development.md).
#   make check   fmt + lint + test, run before every push
#   make deny    licences, advisories and bans of the dependency tree (needs cargo-deny)
#   make bench   speed of the prosody front end and the whole engine on 60 s of synthetic audio (release)
.PHONY: check fmt lint test deny bench
check: fmt lint test
fmt:
	cargo fmt --all -- --check
lint:
	cargo clippy --workspace --all-targets -- -D warnings
test:
	cargo test --workspace
deny:
	cargo deny check
bench:
	cargo run --release -p magpie-affect --example prosody_speed && cargo run --release -p magpie-affect --example engine_speed
