# offline-agent-pod

Quelloffene Coding-Agenten mit einem lokalen Sprachmodell in einem rootless
Podman-Pod ohne Netzwerkzugang. Der Agent kann den Code eines ausgewählten
Repositorys ändern, sonst nichts auf dem Rechner.

Die englische Fassung dieser Beschreibung steht in [README.md](README.md).

## Funktionsweise

`oap run` legt pro Sitzung einen Podman-Pod mit zwei Containern an:

```
Pod (--network none, nur Loopback)
+------------------------------+    +--------------------------------+
| llm                          |<---| agent                          |
| llama-server auf 127.0.0.1   |    | z.B. little-coder              |
| Modelldatei nur lesbar       |    | nur das gewählte Repository    |
| kein Repository              |    | keine Modelle, keine Geräte    |
+------------------------------+    +--------------------------------+
```

- Der Pod hat kein Netz: kein Internet, kein LAN, keine Dienste des Hosts.
- Das Repository ist schreibbar eingebunden, sein `.git` nur lesbar (keine
  Hooks, keine Git-Konfiguration, keine Commits durch den Agenten). Worktrees
  und Submodule sind berücksichtigt.
- Dateien oder Ordner außerhalb des Repositorys lassen sich mit
  `--include PFAD` nur lesbar hinzufügen; im Container liegen sie unter
  `/mnt/include/NAME`.
- Umgebungsvariablen, Zugangsdaten und Home-Verzeichnis des Hosts gelangen
  nicht in den Container. Beide Container laufen mit schreibgeschütztem
  Root-Dateisystem, ohne Capabilities und als der Benutzer des Hosts
  (rootless, `keep-id`).
- Beendet sich der Agent, wird der Pod entfernt und das Modell gestoppt.
- Danach listet `oap` geänderte Dateien auf, die der Host später ausführen
  könnte (Makefile, conftest.py, `.vscode/`, Git-Hooks, neue verschachtelte
  `.git` usw.).

Wogegen es nicht schützt: Code, den der Agent schreibt, läuft auf dem Host,
sobald er dort verwendet wird (Tests, make, Editor-Tasks). Änderungen vorher
prüfen (`git diff`) oder Tests mit `oap shell` ausführen. Container teilen
sich den Kernel mit dem Host.

## Voraussetzungen

- Linux mit rootless Podman ab 4.4 (Zielsysteme: Linux Mint 22.3,
  Fedora 44/45 mit SELinux)
- Python ab 3.12 (nur Standardbibliothek)
- Eine GGUF-Modelldatei und ausreichend Arbeitsspeicher dafür
- Optional, Backend `vulkan`: GPU mit Vulkan-Treiber und Zugriff auf
  `/dev/dri/renderD*` (Gruppe `render`)

## Installation

```
git clone https://github.com/nnebojsa/offline-agent-pod.git
ln -s "$PWD/offline-agent-pod/oap" ~/.local/bin/oap
oap init        # legt ~/.config/offline-agent-pod/config.toml an
vim ~/.config/offline-agent-pod/config.toml   # repo_base und [models.*]
oap build       # baut die Agent-Images, lädt das llama.cpp-Image
oap check
```

Nur `oap build` braucht Netzwerkzugang.

## Verwendung

```
oap run                      # Agent für das Repository im aktuellen Verzeichnis
oap run mein-repo            # Repository unter repo_base
oap run ~/src/anderes        # beliebiger Pfad
oap run mein-repo --model coder30b --backend vulkan --mode manual
oap run mein-repo -- --eine-agent-option
oap run mein-repo --include /tmp/skeleton.txt   # nur lesbar unter /mnt/include/skeleton.txt
oap shell mein-repo          # bash mit Python und pytest, ohne Modell, ohne Netz
oap logs                     # Log des llama-servers der laufenden Sitzung verfolgen
oap status                   # laufende Sitzungen: Modell, Modelldatei, Backend, CPU und RAM
oap check mein-repo          # nur Voraussetzungen prüfen, startet nichts
oap list                     # Modell- und Agent-Profile
```

Agenten (`--agent NAME`, bauen mit `oap build --agent NAME` oder `--all`):

| Agent | Rückfrage-Modi (`--mode`) |
|---|---|
| `little-coder` | `auto` (Standard), `manual`, `accept-all` |
| `opencode` | `auto` (Standard, alles erlaubt), `manual` (Rückfrage vor Änderungen und Shell-Befehlen) |
| `aider` | `auto` (Standard, bestätigt alles selbst), `manual` (aider fragt wie gewohnt nach) |
| `cline` | `auto` (Standard, Werkzeuge ohne Rückfrage), `manual` (Rückfrage vor jedem Werkzeugaufruf) |

## Konfiguration

Alle Optionen sind in [config.example.toml](config.example.toml) beschrieben,
die Build-Argumente in den Containerfiles unter [containers/](containers/).

## Lizenz

Apache License 2.0, siehe [LICENSE](LICENSE).
