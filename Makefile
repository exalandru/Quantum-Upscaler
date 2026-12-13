# Quantum Upscaler -- root entry point. The app's own build steps are in src/app/Makefile.
ROOT      := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
DIST      := $(ROOT)/dist
ENGINEDIR := $(ROOT)/src/engine
APPDIR    := $(ROOT)/src/app
APPNAME   := Quantum Upscaler.app
APP       := $(DIST)/$(APPNAME)

.PHONY: release help build app test test-engine test-app install dmg run clean

help:
	@printf '%s\n' \
		'make app            Build dist/Quantum Upscaler.app (engine + app, ad-hoc signed)' \
		'make test           Run the engine and app test suites (several minutes)' \
		'make test-engine    Run the engine suite only (needs the GPU)' \
		'make test-app       Run the app suite only (about 2 minutes)' \
		'make install        Copy the app to /Applications (refuses while Upscaler is running)' \
		'make dmg            Package the app into dist/Quantum-Upscaler-<version>.dmg' \
		'make run            Build and open the app' \
		'make clean          Remove dist/, build/ and the SwiftPM build directories'

build: app

app:
	$(MAKE) -C "$(APPDIR)" app APP="$(APP)"

test: test-engine test-app

# Both suites run through scripts/swift-test-guarded.sh: it kills the run when the summed PHYSICAL footprint
# (MLX/Metal memory included, unlike RSS) of the test process tree exceeds TEST_MEM_LIMIT_GB, and prints the peak.
# Defaults are per suite (engine 32, app 8); an environment or command-line TEST_MEM_LIMIT_GB overrides them.
GUARD := $(ROOT)/scripts/swift-test-guarded.sh

# The goldens were captured with MLX's Winograd convolution off; with it on, the conv-heavy parity tests drift.
test-engine: TEST_MEM_LIMIT_GB ?= 32
test-engine:
	cd "$(ENGINEDIR)" && MLX_CONV_WINOGRAD=0 TEST_MEM_LIMIT_GB=$(TEST_MEM_LIMIT_GB) "$(GUARD)"

test-app: TEST_MEM_LIMIT_GB ?= 8
test-app:
	cd "$(APPDIR)" && TEST_MEM_LIMIT_GB=$(TEST_MEM_LIMIT_GB) "$(GUARD)"

install: app
	@if pgrep -x QU >/dev/null; then echo "Upscaler is running: quit it first."; exit 1; fi
	rm -rf "/Applications/$(APPNAME)" /Applications/QU.app
	cp -R "$(APP)" "/Applications/$(APPNAME)"
	@echo "installed /Applications/$(APPNAME)"

dmg: app
	"$(ROOT)/tools/make-dmg.sh"

run: app
	open "$(APP)"

# The only way to build what gets published: the kind of release is explicit (PRERELEASE=rc.N, or PRERELEASE= for a final), the tree is
# committed, and ../QuantumKit sits on the tag of QUANTUMKIT_VERSION (scripts/release-guard.sh). With QUANTUM_SIGN_IDENTITY set to a
# Developer ID, the app and the image are signed with it, notarized and stapled (scripts/sign.sh); a final requires it.
release:
	@scripts/release-guard.sh "$(origin PRERELEASE)"
	QUANTUM_NOTARIZE=$${QUANTUM_SIGN_IDENTITY:+1} $(MAKE) dmg

clean:
	rm -rf "$(DIST)" "$(ROOT)/build" "$(ENGINEDIR)/.build" "$(APPDIR)/.build"
