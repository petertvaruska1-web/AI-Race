#!/bin/sh
# AI Race helper setup for a Mac: it lets this Mac train and run AIs for an AI Race game.
# The game serves it with its address and the player's own key filled in, and its "Get the helper"
# shows the Terminal line that runs it. Everything goes to ~/Library/AIRaceHelper, and the
# AI Race Helper app (which "Connect your computer" opens) to ~/Applications. Running the same line
# again updates the helper, or carries on after a stop. It needs an Apple chip (M1 or later) and
# macOS 14 or later, as the AI library does.

GAME_URL='{{URL}}'
KEY='{{KEY}}'
HELPER_HOME="$HOME/Library/AIRaceHelper"
ML="$HELPER_HOME/ml"
DATA="$HELPER_HOME/data"
APP="$HOME/Applications/AI Race Helper.app"
LSREGISTER=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister

say() {
  printf '\n\033[36m%s\033[0m\n' "$1"
}

fail() {
  printf '\n\033[31mThe setup stopped: %s\033[0m\n' "$1"
  printf '\033[31mRun the same line again; it carries on where it stopped.\033[0m\n'
  exit 1
}

# All of it runs from here, once the whole script has arrived (it comes through a pipe).
main() {
  [ "$(uname -s)" = "Darwin" ] || fail "this setup is for a Mac. On Windows, use the game's setup file."
  [ "$(uname -m)" = "arm64" ] || fail "the helper needs a Mac with an Apple chip (M1 or later)."
  major="$(sw_vers -productVersion | cut -d. -f1)"
  [ "${major:-0}" -ge 14 ] 2>/dev/null || fail "the helper needs macOS 14 (Sonoma) or later."

  say "Setting up the AI Race helper. The first time takes about 15 minutes."
  mkdir -p "$HELPER_HOME" || fail "the folder $HELPER_HOME could not be made."

  # 1. uv installs Python and the AI libraries for the helper. A new one goes in the helper's
  # own folder, and nothing else on the Mac is changed.
  UV="$(command -v uv)"
  if [ -z "$UV" ] && [ -x "$HELPER_HOME/bin/uv" ]; then
    UV="$HELPER_HOME/bin/uv"
  fi
  if [ -n "$UV" ]; then
    say "Step 1 of 5: uv is already installed."
  else
    say "Step 1 of 5: installing uv (it installs Python for the helper)..."
    curl -LsSf https://astral.sh/uv/install.sh \
      | env UV_INSTALL_DIR="$HELPER_HOME/bin" UV_NO_MODIFY_PATH=1 sh \
      || fail "uv could not be installed."
    UV="$HELPER_HOME/bin/uv"
    [ -x "$UV" ] || fail "uv could not be installed."
  fi

  # 2. The helper's code, from the game.
  say "Step 2 of 5: downloading the helper from the game..."
  curl -fsSL -H "Authorization: Bearer $KEY" -o "$HELPER_HOME/ml.zip" "$GAME_URL/helper/ml.zip" \
    || fail "the helper could not be downloaded from the game."
  # The code is replaced; the installed libraries (.venv) stay, so an update is quick.
  rm -rf "$ML/src"
  mkdir -p "$ML"
  unzip -q -o "$HELPER_HOME/ml.zip" -d "$ML" || fail "the helper's download was damaged."
  rm -f "$HELPER_HOME/ml.zip"

  # 3. Python and the AI libraries.
  say "Step 3 of 5: installing Python and the AI libraries (under 1 GB the first time)..."
  (cd "$ML" && "$UV" sync) </dev/null || fail "Python and the AI libraries could not be installed."

  # 4. The game's data (the same for every player in the game).
  say "Step 4 of 5: downloading the game's data (about 1.1 GB the first time)..."
  "$UV" run --project "$ML" airace-ml fetch-data --server "$GAME_URL" --key "$KEY" \
    --data-root "$DATA" </dev/null || fail "the game's data could not be downloaded."

  # 5. "Connect your computer" in the game opens an airace-helper:// link. The AI Race Helper app
  # takes it and starts the helper in a Terminal window; opened by itself, the app asks for the
  # game's address (it changes every session).
  say "Step 5 of 5: letting the game start the helper..."
  (umask 077 && printf '%s\n' "$KEY" >"$HELPER_HOME/key.txt") || fail "the key could not be saved."
  cat >"$HELPER_HOME/start.sh" <<EOF
#!/bin/sh
# Starts the AI Race helper for a game link (airace-helper://...) or a game's address.
export PYTORCH_ENABLE_MPS_FALLBACK=1
link="\$(printf '%s' "\$1" | tr -d '[:space:]')"
case "\$link" in
  airace-helper://*) ;;
  *) link="airace-helper://connect?url=\$link&key=\$(tr -d '[:space:]' <"$HELPER_HOME/key.txt")" ;;
esac
exec "$UV" run --project "$ML" airace-ml worker --server "\$link" --data-root "$DATA" --device auto
EOF
  chmod +x "$HELPER_HOME/start.sh" || fail "the helper's start file could not be made."
  cat >"$HELPER_HOME/helper.applescript" <<EOF
-- The AI Race Helper app: "Connect your computer" in the game opens it with a game link; opened
-- by itself, it asks for the game's address. Either way the helper runs in a Terminal window.
on run
	set asked to display dialog "Paste the game's address (your friend sends it; it starts with https://)" default answer "" with title "AI Race Helper"
	startHelper(text returned of asked)
end run

on open location gameLink
	startHelper(gameLink)
end open location

on startHelper(what)
	tell application "Terminal"
		activate
		do script (quoted form of "$HELPER_HOME/start.sh") & " " & (quoted form of what)
	end tell
end startHelper
EOF
  mkdir -p "$HOME/Applications"
  rm -rf "$APP"
  osacompile -o "$APP" "$HELPER_HOME/helper.applescript" >/dev/null 2>&1 \
    || fail "the AI Race Helper app could not be made."
  plist="$APP/Contents/Info.plist"
  /usr/libexec/PlistBuddy -c "Set :CFBundleIdentifier com.airace.helper" "$plist" >/dev/null 2>&1 \
    || /usr/libexec/PlistBuddy -c "Add :CFBundleIdentifier string com.airace.helper" "$plist" \
    || fail "the AI Race Helper app could not be made."
  /usr/libexec/PlistBuddy \
    -c "Add :CFBundleURLTypes array" \
    -c "Add :CFBundleURLTypes:0 dict" \
    -c "Add :CFBundleURLTypes:0:CFBundleURLName string AI Race helper" \
    -c "Add :CFBundleURLTypes:0:CFBundleURLSchemes array" \
    -c "Add :CFBundleURLTypes:0:CFBundleURLSchemes:0 string airace-helper" \
    "$plist" >/dev/null || fail "the AI Race Helper app could not be made."
  # The app changed after it was made, so it is signed again (on this Mac only, no account).
  codesign --force --sign - "$APP" >/dev/null 2>&1
  "$LSREGISTER" -f "$APP" >/dev/null 2>&1

  say "All done. In the game, press 'Connect your computer' to start the helper."
  printf '%s\n' "The first time, your browser asks to open AI Race Helper, and your Mac asks whether"
  printf '%s\n' "it may use Terminal: allow both. To start it without the game's button, open"
  printf '%s\n' "AI Race Helper from your Applications folder and paste the game's address."
}

main "$@"
