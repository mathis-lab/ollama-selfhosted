# ollama-lab

Stack Docker Compose pour faire tourner **Qwen4-35B-A3B** en local via Ollama,
avec Open WebUI comme interface de chat.

> Copie publique en lecture seule de mon environnement LLM local.

- `ollama` — serveur d'inférence, API sur `http://localhost:11434`
- `open-webui` — interface web sur `http://localhost:3000`
- `searxng` — métamoteur auto-hébergé qui alimente la recherche web, `http://localhost:8081`
- `trilium` — base de connaissance arborescente, `http://localhost:8080`
- `silverbullet` — base de connaissance en markdown lié (modèle Obsidian), `http://localhost:8083`

Tous les ports sont bindés sur `127.0.0.1` : rien n'est joignable depuis le réseau.

```mermaid
flowchart LR
    user([Navigateur]) -->|127.0.0.1:3000| webui[Open WebUI]
    webui -->|API :11434| ollama[Ollama<br/>Qwen4-35B-A3B MoE<br/>GPU 12 Go]
    webui -->|recherche web| searx[SearXNG]
    agents([Agents du homelab<br/>via tailnet]) --> ollama
    user --> kb[Trilium · SilverBullet]
```

## Prérequis

- Docker Desktop avec le backend WSL2 et le runtime `nvidia` actif
- Un GPU NVIDIA + drivers récents
- ~30 Go de libre sur le disque où vivent les volumes Docker

## Démarrage

```bash
cp .env.example .env
# Renseigner SEARXNG_SECRET dans .env (obligatoire) :
openssl rand -hex 32
docker compose up -d
```

Puis télécharger le modèle (36 Go, une seule fois — il est stocké dans le volume
`ollama-models` et survit aux `docker compose down`) :

```bash
docker compose exec ollama ollama pull qwen4:35b-a3b
```

Le modèle apparaît ensuite dans le sélecteur d'Open WebUI sur http://localhost:3000.

En CLI :

```bash
docker compose exec ollama ollama run qwen4:35b-a3b
```

Via l'API (endpoint compatible OpenAI) :

```bash
curl http://localhost:11434/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4:35b-a3b",
    "messages": [{"role": "user", "content": "Salut"}]
  }'
```

## Note sur les performances

Le modèle pèse 36 Go en Q4_K_M (dont ~20 Md de paramètres d'embeddings n-gram,
nouveaux avec Qwen4). Sur une RTX 4070 Ti (12 Go de VRAM), Ollama n'offloade donc qu'une partie des couches sur le GPU ; le reste tourne sur CPU
depuis la RAM.

C'est jouable parce que Qwen4-35B-A3B est un MoE à **3 Md de paramètres actifs**
par token : le coût par token reste celui d'un petit modèle, seul le stockage des
poids est gros. Attends-toi tout de même à nettement moins que du plein GPU, et à
un premier chargement long (lecture des 36 Go depuis le disque). Il faut
aussi de la RAM : ~47 Go visibles par WSL suffisent (mesuré le 2026-12-18).

Mesuré sur ce PC (Ollama 0.40.24, contexte 131072, `scripts/bench.py` et
`ollama run --verbose`) :

| Modèle | tok/s | CPU/GPU | Appel d'outil |
| --- | --- | --- | --- |
| `qwen4:35b-a3b` | 31-33 (prompt court) · 27,4 (bench.py) | 65 % / 35 % | ok, avec ou sans raisonnement |
| `qwen3.6:35b-a3b` | 26-34 (prompt court) · 33,8 (bench.py) | 61 % / 39 % | — |

Sur une génération longue (`bench.py`, 3 runs de 256 tokens), qwen3.6 reste ~20 %
plus rapide ; qwen4 a un meilleur prefill (289 contre 215 tok/s). On passe à qwen4
pour la génération plus récente et ses appels d'outils fiables, pas pour la vitesse.

Ollama < 0.40 était bien plus lent (qwen3.6 à 12 tok/s en 0.32.4) : garder
l'image à jour (`docker compose pull ollama && docker compose up -d ollama`).

Les deux leviers principaux, dans `.env` :

- **`OLLAMA_CONTEXT_LENGTH`** — le plus impactant. Qwen4 accepte 1M de contexte,
  mais chaque token de contexte consomme de la VRAM en KV cache, prise directement
  sur celle disponible pour les poids. Baisser à `8192` remonte le débit.
- **`OLLAMA_KV_CACHE_TYPE`** — `q8_0` par défaut, divise environ par deux la VRAM
  du KV cache pour une perte de qualité négligeable.

Pour voir la répartition GPU/CPU réellement retenue :

```bash
docker compose exec ollama ollama ps       # colonne PROCESSOR
docker compose logs ollama | grep -i offload
```

Si tu veux du 100 % GPU, il faut descendre en taille de modèle
(`qwen3.6:27b` en quant basse, ou `qwen3.5:9b`) — aucune quantization de
Qwen4-35B ni de Qwen3.6-35B ne tient dans 12 Go.

## Variantes du modèle

| Tag | Taille | Note |
| --- | --- | --- |
| `qwen4:35b-a3b` | 36 Go | Q4_K_M, le défaut de ce repo (Ollama ≥ 0.40.21) |
| `qwen3.6:35b-a3b` | 24 Go | Q4_K_M, ancien défaut, gardé en repli |
| `qwen3.6:35b-a3b-mtp-q4_K_M` | 23 Go | Multi-token prediction, génération plus rapide |
| `qwen3.6:35b-a3b-nvfp4` | 22 Go | FP4 NVIDIA, surtout intéressant sur Blackwell |
| `qwen3.6:35b-a3b-q8_0` | 39 Go | Trop gros pour 12 Go de VRAM + offload confortable |

Un `ollama pull` d'un autre tag suffit, plusieurs modèles peuvent coexister dans
le volume (`OLLAMA_MAX_LOADED_MODELS=1` limite juste combien sont chargés en
mémoire simultanément).

## Modèle de l'agent du portfolio

Le chat de la home du portfolio (`mathis-lab/fuel-watch`, `systems/agent`) appelle
ce Ollama depuis le cluster, via le nœud Tailscale `ollama-pc`. Il lui faut un
modèle qui **appelle ses outils** au lieu de répondre de mémoire, et vite : le
35B-A3B, à 40 % sur le GPU, mettait ~4 min avec raisonnement et inventait ses
chiffres sans.

D'où un modèle dérivé, `portfolio-agent` ([`models/portfolio-agent.Modelfile`](models/portfolio-agent.Modelfile)) :
`qwen3.5:9b` (6,6 Go, outils + raisonnement), entièrement en VRAM, contexte
fixé à 32K dans le Modelfile (l'API compatible Anthropic ne transmet pas
`num_ctx`, et le `OLLAMA_CONTEXT_LENGTH` du lab peut être bien plus haut).

```bash
docker compose exec ollama ollama pull qwen3.5:9b
docker compose cp models/portfolio-agent.Modelfile ollama:/tmp/portfolio-agent.Modelfile
docker compose exec ollama ollama create portfolio-agent -f /tmp/portfolio-agent.Modelfile
```

Vérifier, modèle chargé (une question depuis le chat, ou `ollama run`) :

```bash
docker compose exec ollama ollama ps   # PROCESSOR : 100% GPU, CONTEXT : 32768
MODEL=portfolio-agent python3 scripts/bench.py
```

Côté portfolio, `AGENT_MODEL=portfolio-agent` dans `systems/agent/deployment.yaml`.
`OLLAMA_MAX_LOADED_MODELS=1` : passer d'Open WebUI (35B) au chat recharge le
modèle, d'où une première réponse plus lente.

## Vérifier le GPU

Aucun setup n'est nécessaire avec Docker Desktop + WSL2 : le runtime NVIDIA monte
les libs et binaires du driver Windows dans le conteneur. Pas de
`nvidia-container-toolkit` à installer. Test du passthrough :

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

**Piège à connaître** : Ollama lit la VRAM *libre* au moment du chargement pour
décider combien de couches offloader. Les applis desktop accélérées (navigateurs,
Electron, overlays de jeu, logiciels RGB) peuvent occuper plusieurs Go — s'il ne
reste presque rien, Ollama offloade zéro couche et tout part sur CPU, alors que le
passthrough fonctionne parfaitement. À vérifier avant de charger :

```bash
nvidia-smi --query-gpu=memory.free --format=csv
```

Viser ≥ 10000 Mio libres. Puis, modèle chargé, contrôler le placement réel :

```bash
docker compose exec ollama ollama ps                        # colonne PROCESSOR
docker compose logs ollama | grep -iE "offload|layers|vram"
```

## Mesurer les performances

Le plus direct, en interactif — `--verbose` affiche les compteurs après chaque
réponse :

```bash
docker compose exec ollama ollama run --verbose qwen4:35b-a3b
```

Trois chiffres à lire dans la sortie :

- **`eval rate`** — tokens générés par seconde. C'est *la* métrique. Limitée par la
  bande passante mémoire, donc directement pénalisée par la part du modèle en RAM.
- **`prompt eval rate`** — vitesse de traitement du prompt (prefill). Limitée par le
  calcul, elle profite bien plus du GPU.
- **`load duration`** — chargement des poids depuis le disque. Énorme au premier
  appel (36 Go), quasi nul ensuite tant que `OLLAMA_KEEP_ALIVE` n'a pas expiré. À
  ignorer dans toute comparaison.

Pour quelque chose de reproductible, le repo inclut un bench qui fait un run de
chauffe puis mesure la médiane sur plusieurs runs à `temperature=0` :

```bash
python3 scripts/bench.py
```

Réglable par variables d'environnement : `MODEL`, `RUNS`, `NUM_PREDICT`, `PROMPT`.
Utile pour chiffrer l'effet d'un changement de `OLLAMA_CONTEXT_LENGTH`, de
quantization ou de KV cache plutôt que de juger à l'œil.

Les mêmes compteurs sont dans chaque réponse de l'API (`total_duration`,
`eval_count`, `eval_duration`… en nanosecondes) :

```bash
curl -s http://localhost:11434/api/generate \
  -d '{"model":"qwen4:35b-a3b","prompt":"Salut","stream":false}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["eval_count"]/(r["eval_duration"]/1e9), "tok/s")'
```

## Traduction de manga (JP → FR/EN)

Un traducteur de manga (manga-image-translator, BallonsTranslator) tourne à côté
de la stack et consomme l'API Ollama comme backend de traduction. Le pipeline
fait l'OCR et le lettrage lui-même ; Ollama ne voit que du texte.

### Choix de la taille de modèle

La tâche est pauvre en raisonnement mais riche en connaissance : les segments
sont courts (une bulle = 10-30 tokens), donc le débit compte peu, mais le
japonais familier — registres, particules finales, sujets omis — décroche
brutalement en dessous d'une certaine taille.

| Taille | Verdict sur du JP → FR |
| --- | --- |
| < 7B | inutilisable : lignes sautées, hallucinations, JSON cassé |
| 7-9B | le sens général passe, le ton et le registre sont ratés |
| 12-14B | plancher pour de la lecture confortable |
| 27-32B | point d'équilibre, au-delà l'API coûte moins cher que le local |

En Q4_K_M il faut compter ~0,6-0,7 Go par milliard de paramètres, plus le KV
cache. Sur les 12 Go de la 4070 Ti, cela plafonne les modèles **denses** à
12-14B entièrement en VRAM (~9 Go pour un 14B) ; un 27B dense demande ~17 Go et
part en offload, à quelques tokens/s — jouable en batch de nuit, pas en
itératif.

**Ce plafond ne s'applique pas au modèle par défaut du repo.**
`qwen4:35b-a3b` (comme `qwen3.6:35b-a3b` avant lui) est un MoE : 35 Md de paramètres stockés, 3 Md actifs par
token. Les paramètres totaux portent la connaissance, les actifs portent le
coût — exactement le bon compromis ici. À tester en premier, avant de
télécharger un 14B dense.

Deux règles qui pèsent plus que la taille :

- **Ne pas descendre sous Q4_K_M.** La dégradation en quantization frappe
  beaucoup plus fort sur les scripts non-latins et sur le respect du format
  JSON que sur l'anglais. Un 12B en Q5 bat un 27B en Q2 sur cette tâche.
- **Garder `OLLAMA_CONTEXT_LENGTH` ≥ 8192.** Le client envoie toutes les lignes
  d'une page en un appel ; ce qui dépasse la fenêtre est tronqué sans erreur et
  les bulles manquantes ne se voient qu'à la relecture.

Le JP → EN est nettement plus fort que le JP → FR sur à peu près tous les
modèles ouverts, déséquilibre des données d'entraînement oblige. Si le français
déçoit, relancer le même modèle en JP → EN : l'écart dit immédiatement si le
problème vient de la taille ou de la paire de langues.

### Brancher le client

Le port Ollama est bindé sur `127.0.0.1` : joignable depuis l'hôte, pas depuis
un autre conteneur.

```bash
# Client sur l'hôte
OPENAI_API_BASE=http://localhost:11434/v1
```

Si le traducteur tourne lui-même en conteneur, `host.docker.internal` ne suffira
pas — un port bindé sur la loopback de l'hôte n'est pas exposé aux conteneurs.
Il faut le rattacher au réseau de la stack et viser le conteneur par son nom :

```bash
docker network connect ollama-lab_default <conteneur>
# puis, côté client :  http://ollama:11434/v1
```

### Mesurer avant de juger

Sur 10 pages représentatives (dialogue, monologue, une scène chargée), comparer
les configs sur deux chiffres avant de regarder la qualité littéraire :
**taux de lignes perdues** et **taux de JSON invalide**. Ces deux métriques
discriminent bien mieux les tailles de modèle que l'impression de lecture.

## Recherche web

Le service `searxng` fournit la recherche à Open WebUI. Aucune clé API, aucune
requête identifiée sortante, pas de rate limit tiers.

Le secret est obligatoire avant le premier démarrage :

```bash
openssl rand -hex 32
```

À coller dans `SEARXNG_SECRET` dans `.env` — le compose refuse de démarrer sinon.

### Les variables d'env ne suffisent pas sur une base existante

`ENABLE_WEB_SEARCH`, `WEB_SEARCH_ENGINE` et `SEARXNG_QUERY_URL` sont des
**`PersistentConfig`** dans Open WebUI : elles ne servent qu'à *initialiser* la base
au premier démarrage. Ensuite c'est la valeur stockée qui fait loi, et l'environnement
est ignoré. Elles n'agissent donc que sur un volume neuf (après `docker compose down -v`).

Si `open-webui` a déjà tourné avant l'ajout de ces variables, il faut passer par
**Panneau d'administration → Paramètres → Recherche web** :

1. Activer *Recherche web*
2. *Moteur* → `searxng`
3. *URL de requête Searxng* → `http://searxng:8080/search?q=<query>`

Le suffixe `/search?q=<query>` est obligatoire, et l'hôte est `searxng` (nom du
conteneur), pas `localhost`.

Pour lire l'état réellement persisté :

```bash
docker compose exec open-webui python -c "import sqlite3; c=sqlite3.connect('/app/backend/data/webui.db'); [print(k,'=',v) for k,v in c.execute('select key,value from config where key like \"web.search.%\"')]"
```

### Puis activer par conversation

Bouton *Intégrations* à côté du `+`, basculer *Recherche web*. C'est un réglage de
session : recharger la page ou changer de chat le remet à off. Sans ça, le modèle
répondra qu'il n'a pas accès au web — et il aura raison.

### Deux points qui comptent sur ce setup

**Le contexte.** Chaque résultat est une page récupérée puis injectée. Par défaut
Open WebUI l'embedde et n'insère que les passages pertinents — d'où le
téléchargement d'un petit modèle d'embedding au premier usage, qui tourne sur CPU.
C'est le bon comportement ici : avec `OLLAMA_CONTEXT_LENGTH=16384`, envoyer des
pages entières saturerait la fenêtre. Si tu préfères tout de même le contenu brut,
`BYPASS_WEB_SEARCH_EMBEDDING_AND_RETRIEVAL=True` — mais monte le contexte en
parallèle, et accepte le coût en vitesse qui va avec.

**Le format JSON.** [searxng/settings.yml](searxng/settings.yml) ajoute `json` aux
formats de sortie. Sans ça SearXNG renvoie `403 Forbidden` à Open WebUI et la
recherche échoue silencieusement. Le rate limiter est désactivé par
`SEARXNG_LIMITER=false` pour la même raison : sa détection de bot prend Open WebUI
pour un scraper.

### Vérifier que ça marche

L'interface SearXNG est consultable directement sur http://localhost:8081, et le
endpoint JSON — celui qu'utilise réellement Open WebUI — se teste ainsi :

```bash
docker compose exec open-webui curl -s "http://searxng:8080/search?q=test&format=json" | head -c 300
```

Si ça renvoie du JSON, la chaîne est bonne. En cas d'échec côté chat :

```bash
docker compose logs searxng
docker compose logs open-webui | grep -i search
```

Deux lignes `ERROR` sont normales dans les logs SearXNG et ne cassent rien :

- `<moteur>: engine init was not successful` avec un HTTP 403 — un moteur amont
  (souvent `wikidata`) refuse les IP de datacenter. SearXNG le suspend et interroge
  les autres ; l'agrégat reste bon.
- `X-Forwarded-For nor X-Real-IP header is set!` — la détection de bot cherche un
  reverse proxy en amont. Il n'y en a pas ici, et le limiter est désactivé de toute
  façon.

## Bases de connaissance

Deux outils tournent en parallèle, sur deux modèles opposés. L'idée est d'en
essayer un de chaque et de garder celui qui colle.

| | Trilium | SilverBullet |
|---|---|---|
| Modèle | Arborescent | Plat, relié par liens |
| Stockage | SQLite | Fichiers `.md` sur disque |
| Structure | Tu ranges dans un arbre | Elle émerge des `[[liens]]` |
| Points forts | Scripting, attributs, clonage d'une note à plusieurs endroits | Simplicité, zéro lock-in, indexable |
| Indexable pour du RAG | Via l'ETAPI, script à écrire | Directement, ce sont des fichiers |

### SilverBullet — le modèle Obsidian

http://localhost:8083, identifiants dans `SB_USER` (`.env`).

Le principe : ton espace est un dossier de fichiers markdown, ici
[`./space`](space) — monté en bind mount et pas en volume nommé, précisément pour
que tu puisses les lire, les versionner ou les indexer sans passer par l'appli.
Tu écris `[[Nom d'une note]]` pour créer un lien, y compris vers une note qui
n'existe pas encore, et chaque note affiche ce qui pointe vers elle.

`space/` est dans le `.gitignore` : si tu veux versionner tes notes, fais-en un
dépôt à part plutôt que de les mêler à la config de la stack.

L'exécution de commandes shell depuis une page est désactivée
(`SB_SHELL_BACKEND=off`). SilverBullet l'active par défaut, ce qui est
discutable pour une base où l'on colle du contenu venu du web. Pour la
réactiver, `SB_SHELL_BACKEND=local` dans `.env` — et de préférence avec
`SB_SHELL_WHITELIST` pour limiter aux commandes voulues.

### Trilium

`trilium` fournit TriliumNext sur http://localhost:8080. Le projet d'origine
(`zadam/trilium`) est archivé ; l'image utilisée ici est
[`triliumnext/trilium`](https://github.com/TriliumNext/Trilium), la continuation
officielle.

Au premier lancement la base n'est pas initialisée : ouvrir l'URL et suivre la
page de setup pour définir le mot de passe. Les notes vivent dans le volume
`trilium-data`.

L'image est suivie en `:latest`, donc un `docker compose pull` peut faire sauter
une version majeure. Pour un contenu auquel tu tiens, épingle un tag dans
[compose.yaml](compose.yaml) (`triliumnext/trilium:v0.9x.y`).

### Aucune des deux n'alimente le modèle automatiquement

Ces bases et Open WebUI sont des applications côte à côte : il n'existe **aucune
intégration native**, le modèle ne voit pas tes notes. Trois chemins, du plus
immédiat au plus propre.

**Tout de suite — Connaissances Open WebUI.** *Espaces de travail →
Connaissances* : on crée une collection, on y dépose des fichiers qu'Open WebUI
découpe et indexe, puis on la convoque dans un chat avec `#`. Depuis
SilverBullet il suffit de déposer les `.md` de [`./space`](space) ; depuis
Trilium, passer par un export Markdown (clic droit sur une arborescence →
Exporter). Manuel, mais opérationnel immédiatement.

**Automatisé — script de synchronisation.** Côté SilverBullet, lire `./space`
et pousser vers l'API de collections d'Open WebUI ; côté Trilium, passer par
l'ETAPI (token dans *Options → ETAPI*). Dans les deux cas c'est du code à
écrire, mais l'écart de difficulté est net : parcourir un dossier contre
dialoguer avec une API.

**Piste à explorer — MCP.** Il existe un serveur MCP communautaire pour
SilverBullet ([silverbullet-mcp](https://github.com/Ahmad-A0/silverbullet-mcp)),
qui exposerait les notes comme outil plutôt que comme corpus indexé. Non testé
ici, et communautaire : à considérer comme une piste, pas comme une solution
établie.

## Commandes utiles

```bash
docker compose logs -f ollama          # logs d'inférence
docker compose exec ollama ollama list # modèles téléchargés
docker compose down                    # stop, volumes conservés
docker compose down -v                 # stop + suppression des modèles (36 Go à re-télécharger)
```
