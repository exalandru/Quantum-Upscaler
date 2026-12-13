# Assembles dist/Quantum Upscaler.app. Called by the root Makefile (`make app`).
ROOT      := $(abspath ../..)
DIST      := $(ROOT)/dist
APP       ?= $(DIST)/Quantum Upscaler.app
# CFBundleVersion: one integer, the repo's commit count (monotonic on this branch). Override with BUILD=<n>.
BUILD     ?= $(shell git -C "$(ROOT)" rev-list --count HEAD)
# QuantumPrerelease: the test-version marker of this build (`rc.2`), read by the in-app update check. Empty for a final: `make app PRERELEASE=`.
PRERELEASE ?= rc.2

.PHONY: engine app

# qu-engine: the native stage engine (SeedVR2, Hone, stabilise, final) in its own process. MLX needs MLX_CONV_WINOGRAD=0;
# the engine also sets it itself.
ENGINEDIR := $(ROOT)/src/engine
engine:
	cd $(ENGINEDIR) && swift build -c release --product qu-engine

# The app bundle (or APP=dist/QU-next.app while a job is rendering): release binary + CLI + engine, ad-hoc signed.
# All media I/O is AVFoundation / VideoToolbox / CoreVideo / ImageIO: no media tool is bundled.
# The engine finds its Metal library as mlx.metallib next to the executable. Resources: the SeedVR2 text embedding, quantum-requirements.json and the
# third-party notice. No model weights are bundled: the app installs them from the shared model store (QuantumStore) on first use.
app: engine
	swift build -c release
	rm -rf "$(APP)"
	mkdir -p "$(APP)/Contents/MacOS" "$(APP)/Contents/Resources"
	BIN=$$(swift build -c release --show-bin-path); \
	  cp $$BIN/QU "$(APP)/Contents/MacOS/QU"; cp $$BIN/QUCLI "$(APP)/Contents/MacOS/qu-cli"
	ENGBIN=$$(cd $(ENGINEDIR) && swift build -c release --show-bin-path); \
	  cp $$ENGBIN/qu-engine "$(APP)/Contents/MacOS/qu-engine"; \
	  cp $$ENGBIN/mlx-swift_Cmlx.bundle/Contents/Resources/default.metallib "$(APP)/Contents/MacOS/mlx.metallib"
	test -n "$(BUILD)" || { echo "BUILD is empty (git rev-list --count HEAD failed)" >&2; exit 1; }
	sed -e 's/__BUILD__/$(BUILD)/g' -e 's/__PRERELEASE__/$(PRERELEASE)/g' Info.plist > "$(APP)/Contents/Info.plist"
	cp Sources/QUCore/Resources/text_pos.safetensors Sources/QUCore/Resources/quantum-requirements.json \
	   Sources/QUCore/Resources/THIRD-PARTY-NOTICES.md "$(APP)/Contents/Resources/"
	cp $(ROOT)/assets/icons/icon.icns "$(APP)/Contents/Resources/AppIcon.icns"
	# The QuantumKit packages' resources (QuantumModels: the suite icons; QuantumUI) are read through their SwiftPM resource bundles.
	cp -R "$$(swift build -c release --show-bin-path)"/QuantumKit_*.bundle "$(APP)/Contents/Resources/"
	"$(ROOT)/scripts/sign.sh" app "$(APP)"
	@echo "built $(APP)"
