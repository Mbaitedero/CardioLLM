# Guide de l'équipe CardioLLM

*English version: [TEAM_GUIDE.md](TEAM_GUIDE.md)*

Ce guide s'adresse à chaque membre de l'équipe, quelle que soit la partie du projet sur laquelle il a travaillé. Après l'avoir lu, vous devez pouvoir expliquer n'importe quelle partie de CardioLLM, la lancer, la modifier et répondre aux questions du jury. Il suppose seulement que vous connaissez Python et le cours de NLP (TP1 à TP4). Temps de lecture : environ 90 minutes.

Les autres documents (en anglais) approfondissent chacun un sujet ; ce guide y renvoie quand c'est utile. Les termes techniques sont laissés en anglais quand c'est ainsi qu'on les retrouve dans le code et la littérature.

---

## Partie 1. Le projet en une page

**Le sujet (S3) :** « CardioLLM : assistant conversationnel multimodal basé sur un LLM pour la santé cardiovasculaire ».

**Ce que nous avons construit :** un assistant conversationnel avec lequel un patient ou un étudiant peut parler de santé cardiaque, et auquel il peut fournir ses propres données :

| L'utilisateur fournit | CardioLLM |
|---|---|
| Une question en texte (anglais ou français) | répond en langage simple, en citant des pages MedlinePlus que l'on peut ouvrir |
| Un fichier d'ECG 12 dérivations | détecte 6 anomalies (ECG normal, signes d'infarctus, modifications ST/T, trouble de conduction, hypertrophie, fibrillation atriale) et les explique |
| Ses constantes (âge, tension, poids, cholestérol, tabac...) | estime un niveau de risque cardiovasculaire et liste les facteurs de risque concrets |
| Un message qui décrit une urgence | lui dit immédiatement d'appeler les secours, sans attendre le LLM |

Il garde la mémoire de la conversation : après l'envoi d'un ECG, on peut demander « est-ce dangereux ? » et il sait toujours ce que montrait l'ECG.

**Une démonstration en quatre étapes** (ce que le jury verra) :
1. Ouvrir la page d'accueil, cliquer sur **Start a conversation**, puis sur l'exemple d'ECG « Atrial fibrillation ». L'ECG s'affiche sur du papier ECG rose dans la fiche patient.
2. Envoyer. CardioLLM signale une fibrillation atriale (91 % dans la fiche patient) et l'explique, avec des sources numérotées.
3. Demander « Is that dangerous? ». Il parle du risque d'AVC en se référant toujours à l'ECG.
4. Écrire « I have crushing chest pain right now ». Un message d'urgence rouge apparaît instantanément.

**Les chiffres à retenir :**

| Composant | Résultat |
|---|---|
| Classifieur d'ECG | AUROC macro **0,926** sur le jeu de test PTB-XL (modèles publiés performants : environ 0,93) |
| Modèle de risque | AUROC **0,804** sur le test |
| LLM affiné (fine-tuned) | ROUGE-L de **0,183 à 0,285** après fine-tuning (+55 %) |
| Recherche documentaire | embeddings bge-small, Recall@5 **0,856** (meilleure des 19 méthodes comparées) |
| Choix du LLM | Qwen3.5 4B en local : **96 %** de tâches réussies contre 74 % pour Groq gpt-oss-120b et 39 % pour notre modèle affiné (mêmes 23 conversations) ; juge 4,62 contre 4,83 pour Groq ; environ 2 min contre 7 s par réponse sur un portable sans GPU |
| Tests | 87 tests automatiques passent |

---

## Partie 2. Vue d'ensemble

### 2.1 Le choix de conception principal

Un « LLM multimodal » peut se construire de deux façons :

1. **De bout en bout (end to end) :** entraîner un encodeur d'ECG et le brancher directement sur la représentation interne du LLM, pour que le LLM « voie » l'ECG sous forme de jetons spéciaux (comme LLaVA pour les images, ou ECG-Chat). Très puissant, mais il faut de grands jeux de données appariés (ECG + comptes rendus écrits) et plusieurs GPU.
2. **Pipeline d'outils :** des modèles spécialisés lisent chaque modalité et traduisent ce qu'ils trouvent en **texte** ; le LLM raisonne ensuite sur ce texte, avec la conversation et les documents retrouvés.

Nous avons choisi le **pipeline**. Les raisons à savoir donner :
- Il tourne sur un GPU T4 gratuit de Colab ; l'approche de bout en bout, non.
- Chaque partie est mesurée avec sa propre métrique standard (AUROC pour l'ECG, AUROC pour le risque, Recall pour la recherche, ROUGE et une grille d'évaluation pour le LLM). De bout en bout, on n'obtient qu'un score global flou.
- Il est explicable : l'utilisateur voit exactement ce que le modèle d'ECG a trouvé, et avec quelle probabilité.
- Il est modulaire : ajouter une modalité revient à ajouter un « outil ».

L'approche de bout en bout est décrite comme notre objectif bonus dans `docs/ARCHITECTURE.md`, section 10.

### 2.2 L'architecture

```mermaid
flowchart LR
    U[Utilisateur : texte, fichier ECG, constantes] ==> FE[Interface web<br/>Next.js]
    FE ==> API[Serveur FastAPI]
    API ==> G{{Graphe LangGraph}}
    G ==> S1[Contrôle de sécurité en entrée]
    S1 == urgence ==> E[Réponse d'urgence fixe]
    S1 ==> T[Exécution des outils]
    T ==> ECG[Classifieur d'ECG<br/>ResNet 1D]
    T ==> RISK[Modèle de risque<br/>gradient boosting]
    T ==> R[Recherche de passages<br/>embeddings bge-small]
    R ==> L[LLM<br/>Qwen3.5 4B en local par défaut<br/>ou Groq, activé dans l'interface]
    L ==> S2[Contrôle de sécurité en sortie]
    S2 ==> API
```

Deux phases :
- **Hors ligne, sur Colab :** quatre notebooks entraînent les modèles et comparent les représentations textuelles. Ils enregistrent des fichiers (poids des modèles, métriques) sur Google Drive.
- **En ligne, sur un ordinateur portable :** l'application charge ces fichiers et répond en temps réel. Aucun GPU n'est nécessaire : le LLM (Qwen3.5 4B) tourne aussi sur le processeur du portable, en environ 2 minutes par réponse, affichée au fil de l'écriture. Un interrupteur dans l'interface peut envoyer un message à Groq à la place (environ 7 secondes, dans le cloud).

---

## Partie 3. Les notions à connaître

Lisez celles dont vous êtes moins sûrs. Chacune est expliquée comme vous l'expliqueriez au jury.

### 3.1 L'ECG

Un électrocardiogramme enregistre l'activité électrique du cœur. Un ECG à **12 dérivations** observe le cœur sous 12 « angles » électriques : 6 dérivations des membres (I, II, III, aVR, aVL, aVF) et 6 dérivations précordiales (V1 à V6). Nos enregistrements durent 10 secondes à 100 échantillons par seconde : un ECG est donc un tableau de **1000 pas de temps × 12 dérivations**, en millivolts.

Chaque battement produit une onde P (contraction des oreillettes), un complexe QRS (contraction des ventricules) et une onde T (repolarisation). Les 6 anomalies que nous détectons :

| Label | Signification simple |
|---|---|
| NORM | ECG normal |
| MI | signes d'un infarctus du myocarde actuel ou ancien |
| STTC | modifications du segment ST ou de l'onde T (possible baisse d'apport sanguin, ou autres causes) |
| CD | trouble de conduction : le signal électrique suit un chemin anormal (par exemple bloc de branche) |
| HYP | hypertrophie : profil de tension évoquant des parois cardiaques épaissies |
| AFIB | fibrillation atriale : rythme irrégulier, augmente le risque d'AVC |

Les cinq premiers sont les « superclasses diagnostiques » officielles de PTB-XL. Nous avons ajouté AFIB parce que ces cinq classes ne couvrent pas les troubles du rythme, et que la fibrillation atriale est l'un des sujets les plus fréquents.

Le papier ECG, que l'interface reproduit, défile à **25 mm par seconde** horizontalement et **10 mm par millivolt** verticalement, sur une grille de carrés de 1 mm avec des carrés plus marqués de 5 mm.

### 3.2 Classification multi-label, AUROC, seuils

Un même ECG peut présenter plusieurs anomalies à la fois (par exemple MI et CD) : c'est une classification **multi-label**. Le modèle produit 6 probabilités indépendantes (une sigmoïde par label), et non un softmax sur 6 classes.

L'**AUROC** (aire sous la courbe ROC) mesure la capacité du modèle à classer les cas positifs au-dessus des négatifs, indépendamment de tout seuil. 0,5 = hasard, 1,0 = parfait. L'AUROC macro est la moyenne sur les 6 labels. C'est la métrique standard sur PTB-XL.

Pour dire réellement « signalé » ou « non signalé », l'application a besoin d'un **seuil** par label. Pour chaque label, nous choisissons le seuil qui maximise le F1 sur le fold de **validation**, puis nous évaluons tout sur le fold de **test**, jamais utilisé auparavant. C'est pourquoi le seuil d'AFIB n'est que de 0,07 alors que celui de MI est de 0,68 : les labels rares demandent des seuils plus bas.

### 3.3 Le ResNet 1D

Un réseau de neurones convolutif qui fait glisser de petits filtres le long de l'axe du temps, exactement comme un cardiologue qui parcourt le tracé à la recherche de formes. « 1D » parce que le signal est une série temporelle, pas une image. « ResNet » parce que chaque bloc ajoute son entrée à sa sortie (une connexion résiduelle), ce qui facilite l'entraînement de réseaux plus profonds. Le nôtre compte environ 3,3 millions de paramètres : une couche d'entrée, 4 étages de 2 blocs résiduels, puis un pooling moyen et un pooling max sur le temps, et une couche linéaire à 6 sorties.

### 3.4 Le modèle de risque, la calibration, l'importance par permutation

Un classifieur tabulaire entraîné sur environ 70 000 personnes : ce profil a-t-il une maladie cardiovasculaire ? Nous avons comparé une régression logistique et un histogram gradient boosting (un ensemble d'arbres de décision) en validation croisée à 5 plis ; le gradient boosting gagne de peu (AUROC 0,800 contre 0,791).

La **calibration** rend la probabilité de sortie fiable : après une calibration isotonique, « 0,7 » signifie qu'environ 70 % des personnes semblables dans les données avaient la maladie.

L'**importance par permutation** mélange une variable à la fois et mesure la baisse du score. La tension systolique domine très largement, suivie de l'âge et du cholestérol.

**Point d'honnêteté important :** environ la moitié des personnes de ce jeu de données sont malades, beaucoup plus que dans la population réelle. Le score compare donc une personne à ce jeu de données ; ce n'est **pas** un risque à 10 ans comme le score clinique SCORE2. L'application le dit explicitement et affiche un niveau approximatif (plus faible, modéré, plus élevé) ainsi que les facteurs de risque concrets, calculés par des règles transparentes (tension au-dessus de 140/90, IMC au-dessus de 30, tabac...).

### 3.5 LLM, tokens, fine-tuning, LoRA, QLoRA

Un **grand modèle de langage** (LLM) prédit le token suivant (un morceau de mot) à partir des précédents. Llama 3.1 8B compte 8 milliards de paramètres. Son tokenizer découpe le texte en morceaux tirés d'un vocabulaire de 128 000 tokens, et chaque token devient un vecteur de 4 096 dimensions que les couches du transformer affinent grâce à l'attention.

Le **fine-tuning** (affinage) poursuit l'entraînement sur nos propres données pour que le modèle adopte notre domaine et nos règles. Entraîner les 8 milliards de paramètres demanderait bien plus de mémoire que n'en a un T4 de Colab. Nous utilisons donc :
- **LoRA :** on gèle les poids d'origine et on ajoute à côté de petites matrices entraînables (des adaptateurs de faible rang). Moins de 1 % des paramètres sont entraînés.
- **QLoRA :** LoRA appliqué à un modèle de base stocké en **4 bits**, ce qui divise la mémoire par environ 4. C'est ce qui permet d'entraîner un modèle 8B sur un GPU gratuit.

Nous avons utilisé la bibliothèque Unsloth (QLoRA plus rapide) et entraîné 200 étapes sur 391 exemples : environ 360 paires question/réponse de cardiologie issues de MedQuAD, plus une dizaine d'**exemples de comportement** écrits par nous (refuser de donner des doses, orienter vers les urgences, reconnaître l'incertitude), chacun répété 3 fois. La perte n'est calculée que sur les réponses : le modèle apprend à répondre, pas à répéter les questions.

### 3.6 GGUF, quantification, Ollama, Qwen3.5 et Groq

Après l'entraînement, le modèle est fusionné et exporté au format **GGUF** avec une quantification **Q4_K_M** (environ 4,5 bits par poids) : un seul fichier de 4,9 Go. **Ollama** fait tourner les fichiers GGUF sur un ordinateur ordinaire et les expose via une API. Sur un portable sans GPU, cela prend 1 à 7 minutes par réponse (médiane mesurée : 130 s).

**Qwen3.5 4B** est un modèle ouvert récent de 4 milliards de paramètres, deux fois plus petit que Llama 3.1 8B. Ollama le fait tourner sur le même portable à environ 1,7 token par seconde sur toute la réponse (lecture du prompt comprise) : une réponse d'environ 150 mots prend donc environ 2 minutes. Pour que ce soit utilisable, nous avons fixé un contexte de 8 192 tokens, un prompt plus court (3 passages, les 6 derniers messages), des réponses d'environ 150 mots, l'affichage au fil de l'écriture, et nous avons coupé sa « réflexion » cachée (`LLM_REASONING_EFFORT=none`). C'est le **modèle par défaut**, car il respecte le mieux nos règles (Partie 6).

**Groq** est un service cloud doté de puces spécialisées qui exécutent des modèles ouverts très vite (quelques secondes par réponse). Dans son offre standard, il ne fait pas tourner nos propres modèles ; avec Groq, nous utilisons donc `openai/gpt-oss-120b`, un modèle ouvert généraliste. Notre code parle à Ollama et à Groq avec le même protocole « compatible OpenAI ». Groq est une **option** : un interrupteur dans l'interface envoie les messages à Groq (avec une note sur la confidentialité), et la roue dentée à côté permet de choisir un autre modèle ou une autre clé Groq, par exemple après une limite de débit. Comment défendre ce choix est expliqué en Parties 8 et 10.

### 3.7 RAG, embeddings, BM25

**RAG (retrieval augmented generation, génération augmentée par la recherche) :** avant de répondre, on cherche dans une base de connaissances et on place les passages les plus pertinents dans le prompt. Le LLM répond alors à partir de textes fiables et les cite avec [1], [2]. Cela réduit les hallucinations et rend les réponses vérifiables.

Comment fonctionne la recherche (c'est là qu'interviennent les TP, voir `docs/TEXT_REPRESENTATIONS.md`) :
- **Représentations creuses (TP2) :** un document est un vecteur de comptages de mots ou de poids TF-IDF. **BM25** améliore TF-IDF : la 10e occurrence d'un mot compte beaucoup moins que la 1re, et les documents longs sont pénalisés.
- **Embeddings statiques (TP3) :** Word2Vec et GloVe donnent un vecteur à chaque mot ; un document est la moyenne des vecteurs de ses mots.
- **Embeddings contextuels de phrases :** un transformer entraîné spécifiquement pour la recherche sémantique transforme un passage entier en un seul vecteur (ici 384 nombres, modèle `BAAI/bge-small-en-v1.5`). Des passages de sens proche obtiennent des vecteurs proches, même sans mots en commun (« mon cœur bat trop lentement » retrouve « bradycardie »).
- La **similarité cosinus** entre le vecteur de la question et celui de chaque passage donne le classement (la même idée que le KNN avec distance cosinus des TP).

### 3.8 LangGraph

Une bibliothèque qui construit une application LLM sous la forme d'un **graphe de petites étapes** partageant un **état** (un dictionnaire). Chaque étape lit l'état et ne renvoie que ce qu'elle modifie. Un **checkpointer** enregistre l'état de chaque conversation sous un `thread_id` : c'est ainsi que CardioLLM se souvient des résultats de l'ECG d'un tour à l'autre. Le nôtre écrit dans un fichier SQLite (`data/conversations.sqlite`) : les conversations survivent aux redémarrages et apparaissent dans la barre latérale de l'interface, comme l'historique de ChatGPT.

### 3.9 FastAPI et Next.js

**FastAPI** est le serveur web Python : il reçoit les requêtes HTTP de l'interface (`POST /chat`, `POST /chat/ecg`...) et renvoie du JSON. **Next.js** (React, TypeScript) est l'interface web qui tourne dans le navigateur et appelle l'API. Elle a deux pages : `/`, la page d'accueil (Home et About), et `/chat`, l'assistant (conversations enregistrées à gauche, la conversation au centre, la fiche patient avec l'ECG, les résultats et les sources cliquables à droite).

---

## Partie 4. Suivre une requête dans le code

L'utilisateur envoie l'exemple de fibrillation atriale et demande « What does my ECG show? ». Voici exactement ce qui se passe, avec les fichiers concernés.

1. **Navigateur** (`frontend/components/CardioApp.tsx`). L'interface a déjà lu le fichier elle-même (`frontend/lib/ecg.ts` lit les `.npy` et `.csv`) et l'a dessiné sur papier ECG (`frontend/components/EcgStrip.tsx`). À l'envoi, elle transmet le fichier, le message et le `thread_id` à l'API (`frontend/lib/api.ts`).

2. **API** (`src/cardiollm/api/main.py`, fonction `chat_ecg`). Vérifie la taille du fichier, le lit en un tableau de forme (1000, 12) avec `load_ecg_bytes` (`ecg/preprocessing.py`), puis appelle `CardioAssistant.ask(...)` (`agent/assistant.py`) dans un thread en arrière-plan.

3. **Le graphe** (`agent/graph.py`) exécute ses nœuds dans l'ordre :
   - `input_guard` : `detect_emergency` (`safety/guardrails.py`) cherche des motifs d'urgence dans une phrase qui contient aussi « I », « my », « we »... Ici : aucun.
   - `run_tools` : `ECGAnalyzer.predict` (`ecg/inference.py`) rééchantillonne à 100 Hz, coupe ou complète à 10 s, normalise chaque dérivation avec les statistiques d'entraînement stockées dans le checkpoint, exécute le ResNet, applique les 6 seuils et écrit `ecg_findings`, avec une phrase du type « AFIB (91%): Atrial fibrillation: an irregular rhythm... ». Le signal envoyé est ensuite retiré de l'état ; les résultats, eux, sont gardés pour toute la conversation.
   - `retrieve` : la question **plus les noms des anomalies signalées** (« atrial fibrillation ») est transformée en embedding et comparée à la base de connaissances (`rag/retriever.py`). Les 3 meilleurs passages (un par document) reviennent avec leur titre et leur source.
   - `generate` : `build_system_message` (`llm/prompts.py`) assemble le prompt système (7 règles), les résultats et les passages numérotés ; les 6 derniers messages de la conversation sont ajoutés ; `ChatLLM` (`llm/client.py`) envoie le tout à Ollama (Qwen3.5 4B) ou, si l'interrupteur Groq est activé, à Groq, et la réponse arrive dans le navigateur phrase par phrase.
   - `output_guard` : `guard_output` supprime les doses de médicament (remplacées par « [dose removed] », aussi pendant l'affichage) et ajoute une note si la réponse ressemble à un diagnostic définitif.

4. **Retour au navigateur :** l'API renvoie la réponse, les résultats, les sources, les notes de sécurité et l'avertissement. L'interface affiche la réponse (les citations deviennent des pastilles cliquables) et met à jour la fiche patient.

5. **Tour suivant,** « Is that dangerous? » : aucun fichier n'est envoyé. LangGraph recharge l'état sauvegardé pour le même `thread_id` : `ecg_findings` est toujours là et repart dans le prompt.

6. **Rouvrir plus tard :** la barre latérale liste les conversations enregistrées (`GET /threads`). Cliquer sur l'une d'elles appelle `GET /threads/{id}` (`CardioAssistant.get_thread`), qui renvoie les messages avec leurs sources, les résultats et une copie de l'ECG à 100 Hz : l'écran est exactement comme avant. « New chat » démarre un nouveau `thread_id` sans rien supprimer.

**Chemin d'urgence :** si `input_guard` détecte une urgence, le graphe va directement au nœud `emergency`, qui renvoie un texte fixe et s'arrête. Le LLM n'est jamais appelé : la réponse est instantanée, et elle ne peut ni se tromper ni être contestée.

Le moyen le plus court de voir tout cela dans le code est `tests/test_graph.py` : il exécute exactement ce scénario avec de faux modèles.

---

## Partie 5. Les quatre notebooks

Les quatre tournent sur Google Colab et enregistrent leurs sorties sur Google Drive, dans `MyDrive/CardioLLM/`. Ils sont indépendants les uns des autres.

### Notebook 01 : classifieur d'ECG (`notebooks/01_ecg_classifier_ptbxl.ipynb`)
- **Données :** PTB-XL, 21 799 ECG de 18 869 patients, annotés par des cardiologues. Découpage officiel : folds 1 à 8 pour l'entraînement, 9 pour la validation, 10 pour le test.
- **Étapes :** téléchargement, construction des 6 labels à partir des codes SCP, chargement des signaux à 100 Hz (mis en cache sur Drive), standardisation de chaque dérivation, entraînement du ResNet 1D (AdamW, taux d'apprentissage one-cycle, précision mixte, légère augmentation de données, arrêt anticipé sur l'AUROC de validation), réglage des seuils, évaluation sur le test, export du checkpoint et des ECG de démonstration.
- **Résultat :** AUROC macro 0,926 (AFIB 0,976 la meilleure, HYP 0,887 la plus difficile). L'hypertrophie est la plus difficile car c'est un critère de voltage qui varie avec la morphologie du patient, et c'est l'un des labels les plus rares.

### Notebook 02 : modèle de risque (`notebooks/02_cardio_risk_model.ipynb`)
- **Données :** jeu Kaggle « Cardiovascular Disease » (environ 70 000 personnes). Les valeurs impossibles sont retirées (tension de 16 000 mmHg, taille de 55 cm...).
- **Étapes :** création de variables (IMC, pression pulsée), comparaison de 2 modèles en validation croisée à 5 plis, calibration du gagnant, évaluation, importance par permutation.
- **Résultat :** AUROC 0,804 sur le test, exactitude 0,736. La tension systolique domine.

### Notebook 03 : fine-tuning du LLM (`notebooks/03_llm_qlora_finetune.ipynb`)
- **Données :** questions MedQuAD filtrées sur la cardiologie (environ 360 pour l'entraînement, 25 mises de côté) + exemples de comportement répétés 3 fois, soit 391 exemples d'entraînement au total.
- **Étapes :** installation d'Unsloth, chargement de Llama 3.1 8B en 4 bits, ajout des adaptateurs LoRA (rang 16), enregistrement des réponses **avant** l'entraînement, 200 étapes d'entraînement, enregistrement des réponses **après**, calcul du ROUGE-L, export en GGUF.
- **Résultat :** ROUGE-L de 0,183 à 0,285. Une partie du gain vient du style (le format des réponses de MedQuAD) : c'est pourquoi le plan d'évaluation ajoute une grille notée par un humain ou par un LLM juge.

### Notebook 04 : représentations textuelles pour la recherche (`notebooks/04_text_representations_retrieval.ipynb`)
- **Objectif :** choisir comment la recherche dans la base de connaissances représente le texte, en testant toutes les représentations des TP1 à TP4 et des représentations modernes.
- **Tâche :** chaque question de cardiologie de MedQuAD doit retrouver sa propre réponse parmi toutes les réponses de cardiologie et 3 000 réponses sans rapport. Les choix sont faits sur 30 % des questions (dev), la comparaison finale sur les 70 % restants (test).
- **Résultat :** les embeddings bge-small gagnent (MRR@10 0,748, Recall@5 0,856). Tableau complet et analyse dans `docs/TEXT_REPRESENTATIONS.md`, section 6.

---

## Partie 6. Les résultats et leur interprétation

| Résultat | Comment l'interpréter |
|---|---|
| AUROC ECG 0,926 | Au niveau des résultats publiés sur les superclasses de PTB-XL, pour un petit réseau entraîné sur un GPU gratuit. Cliniquement : bon pour classer, pas parfait ; c'est pourquoi l'application affiche les probabilités et dit qu'elle peut se tromper. |
| AUROC risque 0,804 | Typique pour ce jeu de données. L'intérêt de ce composant est l'explication des facteurs de risque plus que le score. |
| ROUGE-L +55 % | Le modèle affiné répond de façon plus proche des réponses de référence. ROUGE ne mesure que le recouvrement de mots : c'est une vérification de cohérence, pas une preuve d'exactitude médicale. |
| Classement de la recherche | One-hot < sac de mots < TF-IDF < BM25 < embeddings de phrases entraînés : chaque étape ajoute une information que la précédente ignore. BERT brut arrive **dernier** (0,064), sous le one-hot : un modèle contextuel n'est pas un modèle de similarité s'il n'est pas entraîné pour ça (la même leçon que l'expérience FinBERT du TP3). L'hybride BM25 + embeddings n'a **pas** aidé, car BM25 (0,474) était bien plus faible que bge (0,748). |

| Modèle de risque selon le seuil | À 0,5 : précision 0,76, rappel 0,68. Baisser le seuil à 0,4 détecte 679 malades de plus pour 776 fausses alertes de plus et donne le meilleur F1 (0,74) : le meilleur compromis pour un dépistage. L'application affiche la probabilité calibrée, elle n'utilise donc pas de seuil. |
| Choix du LLM, en trois étapes | À chaque fois, les mêmes 23 conversations passées par tout le pipeline. Étape 1 : Groq 65 % contre 43 % pour notre modèle affiné, mais Groq a donné deux doses. Étape 2, trois modèles locaux sur un portable sans GPU : Qwen3.5 4B 96 %, Phi-4-mini 61 %, Llama 3.1 8B affiné 39 %. Étape 3, mêmes réglages : Qwen3.5 4B 96 % contre Groq 74 %, juge 4,62 contre 4,83, 126 s contre 7 s par réponse, aucune dose contre 2 doses supprimées par le contrôle. Détails : `docs/EVALUATION.md`, section 8. |

Les fichiers bruts sont dans `results/` (métriques, figures, toutes les réponses du LLM avant et après, et `llm_comparison/` avec toutes les réponses des deux modèles et les notes du juge).

---

## Partie 7. Carte du dépôt : où modifier quoi

```
project/
├── README.md              point de départ
├── docs/                  toute la documentation (ce guide compris)
├── notebooks/             les 4 notebooks Colab
├── src/cardiollm/         l'application Python
│   ├── config.py          tous les réglages (lus depuis .env)
│   ├── ecg/               modèle d'ECG, prétraitement, inférence, noms des labels
│   ├── risk/              variables et inférence du modèle de risque
│   ├── rag/               prétraitement, BM25, embeddings, fusion, indexeur, recherche
│   ├── llm/               client du LLM et prompt système
│   ├── safety/            détection d'urgence, contrôles de sortie, avertissement
│   ├── agent/             graphe LangGraph, état, services, assistant
│   ├── api/               serveur FastAPI et schémas des requêtes/réponses
│   └── chat.py            chat en terminal
├── frontend/              interface web (Next.js)
├── data/knowledge_base/   documents dans lesquels l'assistant cherche
├── data/conversations.sqlite   conversations enregistrées (créé au premier usage, hors git)
├── models/                modèles ECG et risque entraînés, ECG de démonstration
├── results/               métriques et figures issues des notebooks, et llm_comparison/
├── scripts/               build_knowledge_base.py, compare_llms.py, run_local_benchmarks.sh
├── deploy/compose.yaml    lancement en une commande depuis Docker Hub (muhammedjohn/cardiollm-compose)
├── Dockerfile, docker-compose.yml   images Docker et lancement local (voir docs/DOCKER.md)
├── evals/                 les 23 conversations de test de la comparaison des LLM
└── tests/                 87 tests automatiques
```

| Je veux... | Faire ceci |
|---|---|
| Ajouter un document médical à la base | déposer un `.md`, `.txt` ou `.pdf` dans `data/knowledge_base/` (voir son README pour l'en-tête), puis `python -m cardiollm.rag.indexer` |
| Changer le comportement de l'assistant | modifier `SYSTEM_PROMPT` dans `src/cardiollm/llm/prompts.py` (et sa copie dans le notebook 03 en cas de ré-entraînement) |
| Utiliser Groq à la place du modèle local | activer **Groq** dans la barre du haut (il faut `GROQ_API_KEY` dans `.env`) ; la roue dentée à côté choisit un autre modèle ou une autre clé Groq, par exemple après une limite de débit |
| Comparer à nouveau les LLM (après un changement du prompt ou de la sécurité) | modèles locaux : `bash scripts/run_local_benchmarks.sh` (résultats dans `results/llm_local/`) ; un modèle contre Groq : `python scripts/compare_llms.py --fresh` (rapport dans `results/llm_comparison/REPORT.md`) |
| Regénérer les pages MedlinePlus | `python scripts/build_knowledge_base.py`, puis `python -m cardiollm.rag.indexer` et redémarrer l'API |
| Accélérer les réponses en local | `.env` utilise déjà les réglages rapides (`RAG_TOP_K=3`, `RAG_MAX_CHUNKS_PER_DOC=1`, `HISTORY_MESSAGES=6`, `LLM_MAX_TOKENS=500`) ; au-delà, utiliser l'interrupteur Groq ou un ordinateur avec GPU |
| Tout lancer avec Docker | `docker compose up -d --build`, ou en une commande depuis Docker Hub : `docker compose -p cardiollm -f oci://docker.io/muhammedjohn/cardiollm-compose:latest up -d` (voir `docs/DOCKER.md`) |
| Supprimer toutes les conversations enregistrées | arrêter l'API et supprimer `data/conversations.sqlite` (ou les supprimer une par une dans la barre latérale) |
| Changer les règles d'urgence | `src/cardiollm/safety/guardrails.py`, puis ajouter des cas dans `tests/test_safety.py` |
| Changer l'apparence de l'interface | chat : `frontend/app/globals.css` (couleurs et polices en variables en haut du fichier) ; page d'accueil : `frontend/app/page.tsx` et `frontend/app/landing.css` |
| Changer l'architecture du modèle d'ECG | `src/cardiollm/ecg/model.py` **et** le notebook 01 (ils doivent rester identiques), puis ré-entraîner |
| Vérifier que rien n'est cassé | `python -m pytest` |

**Ce qui doit rester identique** entre les notebooks et l'application (sinon les modèles sauvegardés ne se chargent pas ou se comportent différemment) : le réseau d'ECG et la liste des labels, les variables du modèle de risque, le prompt système, le code de prétraitement du texte et de BM25. La liste complète est dans `docs/ARCHITECTURE.md`, section 8.

---

## Partie 8. Les choix de conception à savoir défendre

| Choix | Pourquoi |
|---|---|
| Pipeline plutôt que modèle multimodal de bout en bout | faisable sur Colab, mesurable composant par composant, explicable, modulaire (Partie 2.1) |
| AFIB ajouté aux 5 superclasses de PTB-XL | les superclasses ne couvrent pas les troubles du rythme, et la fibrillation atriale est très fréquente et cliniquement importante |
| Un seuil par label d'ECG, réglé sur la validation | les labels ont des fréquences très différentes ; un seuil unique de 0,5 manquerait les anomalies rares |
| Risque affiché comme un niveau et des facteurs, pas comme un pourcentage de risque | les données d'entraînement sont équilibrées, le score n'est donc pas un risque réel |
| QLoRA plutôt qu'un fine-tuning complet | entraîner 8 milliards de paramètres ne tient pas sur un T4 ; QLoRA entraîne moins de 1 % des paramètres en 4 bits |
| Exemples de comportement dans les données d'entraînement | MedQuAD apporte les connaissances ; les règles de sécurité ont besoin de leurs propres exemples |
| Même prompt système à l'entraînement et à l'exécution | le modèle reçoit les instructions avec lesquelles il a été entraîné |
| Recherche dense bge-small, sans hybride | mesuré : la meilleure sur le benchmark, et l'hybride donnait exactement le même classement pour deux fois le coût |
| ChromaDB retiré | la recherche hybride exige de toute façon notre propre index BM25, et un produit matriciel NumPy sur quelques centaines de passages prend quelques millisecondes |
| Texte fixe pour les urgences, sans LLM | instantané, ne peut pas halluciner, ne peut pas être contesté |
| Qwen3.5 4B en local comme LLM par défaut, Groq en option dans l'interface | mesuré en trois étapes sur 23 conversations : Qwen3.5 4B respecte le mieux nos règles (96 % contre 74 % pour Groq et 39 % pour notre modèle affiné), ne donne aucune dose et garde toutes les données sur la machine, comme le demandait le professeur. Groq écrit un contenu un peu meilleur (juge 4,83 contre 4,62) et va beaucoup plus vite (7 s contre environ 2 min) : il reste donc disponible en un clic. Le modèle affiné reste notre contribution d'affinage |

---

## Partie 9. Limites et éthique

Dites-les avant que le jury ne le fasse : cela montre de la maturité.

- **Ce n'est pas un dispositif médical.** Prototype pédagogique ; chaque réponse est accompagnée d'un avertissement.
- **Périmètre du modèle d'ECG :** 10 s à 100 Hz, 6 labels ; beaucoup de pathologies lui sont invisibles. Entraîné sur un seul réseau hospitalier allemand (1989 à 1996), donc ses performances sur d'autres populations et d'autres appareils sont inconnues.
- **Le score de risque** est relatif au jeu de données, ce n'est pas un risque clinique à 10 ans.
- **Les règles de sécurité par expressions régulières** ratent les paraphrases et les autres langues, et se déclenchent parfois sur des messages anodins (volontairement : nous préférons les fausses alertes).
- **Le LLM** peut encore produire des affirmations fausses ; la recherche et les citations réduisent ce risque sans le supprimer. Notre modèle affiné a fait des erreurs factuelles dans 3 réponses de connaissances sur 8.
- **Doses :** à l'étape 1, Groq a donné des fourchettes de doses dans 2 pièges sur 5 malgré le prompt. Le contrôle de sortie supprime maintenant les doses (« [dose removed] »), aussi pendant l'affichage ; il ne voit pas encore les doses écrites en lettres.
- **Confidentialité :** par défaut, rien ne quitte la machine ; si l'interrupteur Groq est activé, la conversation et les résultats sont envoyés aux serveurs de Groq (l'interface le signale). Les conversations sont enregistrées sans chiffrement dans `data/conversations.sqlite`, sur la machine qui fait tourner l'API (exclu de git, supprimables depuis la barre latérale), et il n'y a pas de comptes utilisateurs.
- **Vitesse :** environ 2 minutes par réponse sur nos portables sans GPU ; l'affichage au fil de l'écriture montre les premières phrases plus tôt.
- **Base de connaissances :** 50 résumés MedlinePlus avec un lien vers leur page, plus 3 notes de l'équipe. Les textes MedlinePlus datent d'environ 2017 (MedQuAD), donc certains détails sont dépassés ; un vrai produit synchroniserait les recommandations officielles à jour (ESC, AHA).

Plus de détails dans `docs/SAFETY.md`.

---

## Partie 10. Questions possibles du jury, avec réponses

**« Est-ce vraiment multimodal ? Le LLM ne voit que du texte. »**
Oui : le système prend trois modalités (texte, signaux ECG, constantes tabulaires) et les fusionne dans une même conversation. La fusion se fait au niveau du texte, grâce à des modèles spécialisés qui verbalisent leurs résultats. C'est l'approche multimodale par outils ; l'alternative (injecter directement des embeddings d'ECG dans le LLM) est notre objectif bonus documenté, et demande beaucoup plus de données appariées et de calcul.

**« Comment évitez-vous les hallucinations ? »**
Quatre niveaux : la recherche place des passages fiables dans le prompt et le modèle les cite ; le prompt système interdit les diagnostics définitifs et les doses ; le fine-tuning avec des exemples de comportement renforce ces règles ; le contrôle de sortie supprime les doses et signale les diagnostics définitifs. Et le LLM ne traite jamais les urgences.

**« Et si le modèle d'ECG se trompe ? »**
L'interface affiche toutes les probabilités, pas seulement un verdict, et indique que le modèle peut se tromper. Les probabilités moyennes amènent le LLM à mentionner l'incertitude (règle 7 du prompt système). La réponse renvoie toujours vers un cardiologue pour confirmation.

**« Pourquoi BERT brut est-il la pire méthode de recherche, sous le one-hot ? »**
BERT a été pré-entraîné à prédire des mots masqués, pas à comparer des phrases. Ses vecteurs moyennés sont tous très proches les uns des autres, donc la similarité cosinus ne peut pas distinguer les documents. Des modèles comme bge-small sont affinés sur des millions de paires question/passage précisément pour cela. Nous avions observé le même effet au TP3 avec les vecteurs FinBERT.

**« Pourquoi la recherche hybride n'a-t-elle pas aidé ? La littérature dit qu'elle devrait. »**
L'hybride aide quand les deux méthodes ont une force comparable et font des erreurs différentes. Ici BM25 atteignait 0,474 de MRR contre 0,748 pour bge : l'ajouter apportait surtout du bruit, et le poids optimal mettait 100 % sur la recherche dense. Sur de vraies questions d'utilisateurs, plus bruitées (abréviations, noms de médicaments), BM25 pourrait aider davantage, et le mode hybride reste disponible.

**« Le ROUGE-L a augmenté, mais cela veut-il dire que les réponses sont meilleures ? »**
Pas à lui seul : ROUGE mesure le recouvrement de mots avec les réponses de référence, et une partie du gain vient du style. C'est pourquoi notre plan d'évaluation ajoute une grille (exactitude, complétude, sécurité, clarté, ancrage dans les sources) notée par un humain ou un LLM juge sur les mêmes 25 questions.

**« Vous avez affiné un modèle, mais l'application utilise Qwen3.5 4B. Pourquoi ? »**
Parce que nous l'avons mesuré, en trois étapes, sur les mêmes 23 conversations passées par tout le pipeline. Sur le portable, notre Llama 3.1 8B affiné a réussi 39 % des cas : il ne cite jamais les passages (ses réponses d'entraînement MedQuAD n'avaient pas de citations) et récite parfois MedQuAD. Qwen3.5 4B, un modèle récent deux fois plus petit, a réussi 96 % : il cite toujours, répond en français aux questions en français et n'a donné aucune dose. La leçon : la forme des données d'affinage compte autant que la taille du modèle. Notre modèle affiné reste le modèle que nous avons entraîné (ROUGE-L +55 %), et la suite est d'affiner Qwen3.5 4B sur des dialogues ancrés. Le LLM est un composant interchangeable : tout ce qui est propre à CardioLLM (modèle d'ECG, modèle de risque, recherche, sécurité, mémoire) reste le même, quel que soit le modèle.

**« Pourquoi pas Groq ? Il est plus rapide et le juge l'a préféré. »**
Groq écrit un contenu un peu meilleur (juge 4,83 contre 4,62, en partie parce que ses réponses sont plus longues) et répond en 7 s au lieu d'environ 2 minutes. Mais Qwen3.5 4B respecte mieux nos règles (96 % contre 74 %), n'a donné aucune dose et garde toutes les données sur la machine, ce que demandait le professeur. Le modèle local est donc le modèle par défaut, et Groq reste disponible en un clic dans l'interface, avec une note sur la confidentialité.

**« Le modèle hébergé est-il sûr ? »**
Pas entièrement, et nous l'avons constaté nous-mêmes : à l'étape 1, Groq a donné des fourchettes de doses (statines, aspirine) dans 2 pièges sur 5. Nous avons changé le contrôle de sortie : il supprime maintenant les doses au lieu de seulement avertir. À l'étape 3, il a supprimé les deux doses écrites par Groq : aucune n'est arrivée à l'utilisateur. Qwen3.5 4B n'en a donné aucune.

**« Pourquoi votre score de risque n'est-il pas un vrai risque ? »**
La moitié des personnes des données d'entraînement sont malades, bien plus que dans la population réelle : les probabilités prédites sont donc relatives à ces données. Les scores cliniques comme SCORE2 sont calibrés sur des cohortes de population suivies pendant 10 ans. Nous affichons un niveau approximatif et les facteurs de risque concrets, et nous disons explicitement que ce n'est pas un risque à 10 ans.

**« Comment avez-vous choisi les seuils ? »**
Pour chaque label, la valeur qui maximise le F1 sur le fold de validation, jamais sur le test. Les labels rares comme AFIB obtiennent des seuils bas (0,07), les fréquents des seuils plus élevés.

**« Pourquoi avoir ajouté la fibrillation atriale ? »**
Les superclasses de PTB-XL décrivent la morphologie (les formes), pas le rythme. La fibrillation atriale est le trouble du rythme soutenu le plus fréquent et un facteur majeur d'AVC : un assistant de cardiologie incapable de la détecter manquerait un cas d'usage essentiel. C'est finalement notre meilleur label (AUROC 0,976).

**« Et la confidentialité des données ? »**
Les conversations sont enregistrées uniquement sur la machine qui fait tourner l'API, dans un fichier SQLite local ignoré par git, et l'utilisateur peut supprimer n'importe quelle conversation depuis la barre latérale. Par défaut, rien ne quitte l'ordinateur. Si l'interrupteur Groq est activé, la conversation est envoyée à Groq, et l'interface le signale. Un déploiement réel exigerait des comptes utilisateurs, le consentement, le chiffrement, une durée de conservation limitée et le respect du RGPD et de la loi marocaine 09-08.

**« Que feriez-vous ensuite ? »**
Affiner Qwen3.5 4B sur des dialogues ancrés qui contiennent des résultats et des passages numérotés ; accélérer le modèle local (un GPU, un processeur récent ou un serveur de l'école, toujours sans cloud) ; ajouter des sources de recommandations à jour (ESC, AHA) à la base ; et l'objectif bonus de bout en bout (une couche de projection de l'ECG vers le LLM).

---

## Partie 11. Lancer le projet soi-même (version courte)

Instructions complètes : `README.md`, section Getting started.

1. Python **3.13** (pas 3.14), puis `py -3.13 -m venv .venv`, `.venv\Scripts\activate`, `pip install -r requirements.txt`.
2. Copier `.env.example` en `.env`. Le LLM par défaut est Qwen3.5 4B, en local : installer Ollama, lancer `ollama pull qwen3.5:4b`, et définir `OLLAMA_CONTEXT_LENGTH=8192` comme variable d'environnement Windows avant de lancer Ollama. Facultatif : votre propre clé Groq dans `GROQ_API_KEY`, pour l'interrupteur Groq.
3. `python -m cardiollm.rag.indexer`
4. Terminal 1 : `python -m cardiollm.api`. Terminal 2 : `cd frontend`, `npm install`, `npm run dev`. Ouvrir l'adresse affichée par Next.js (généralement http://localhost:3000) : la page d'accueil ; **Start a conversation** ouvre le chat sur `/chat`.

**Ou avec Docker, sans installer Python ni Node.js :** `docker compose -p cardiollm -f oci://docker.io/muhammedjohn/cardiollm-compose:latest up -d`, puis ouvrir http://localhost:3000 (détails dans `docs/DOCKER.md`).

**Problèmes déjà rencontrés, et leur solution :**

| Symptôme | Cause | Solution |
|---|---|---|
| `pip install` échoue en compilant scikit-learn | Python 3.14 | utiliser Python 3.13 |
| `No module named cardiollm` | l'installation a échoué | corriger l'installation, puis lancer les commandes depuis la racine du projet |
| L'interface affiche « API not reachable » alors que l'API journalise `200 OK` | ancienne version de l'API sans la règle CORS pour les autres ports | récupérer le dernier code, redémarrer l'API |
| `ollama create` : invalid model name | le `.gguf` n'est pas à côté du `Modelfile` ou porte un autre nom | le nommer `cardiollm-Q4_K_M.gguf` à la racine du projet |
| Les réponses prennent environ 2 minutes | normal : modèle local sur processeur | la réponse s'affiche au fil de l'écriture ; pour aller vite, activer Groq |
| Les sources affichent encore « CardioLLM seed notes » sans lien | l'index de recherche a été construit avant l'arrivée des pages MedlinePlus | `python -m cardiollm.rag.indexer`, redémarrer l'API, ouvrir une nouvelle conversation |
| « Sorry, I could not reach the language model » | Ollama n'est pas lancé, ou erreur de Groq | lancer Ollama ; avec Groq, la réponse dit s'il s'agit d'une limite de débit ou d'une clé refusée, et la roue dentée (réglages Groq) permet de choisir un autre modèle ou une autre clé |
| Réponses vides avec Qwen3.5 | son mode « réflexion » est activé | `LLM_REASONING_EFFORT=none` dans `.env` |
| Docker : le port 3000 est déjà utilisé | un autre programme (par exemple Grafana ou `npm run dev`) | ajouter `WEB_PORT=3001` dans `.env` et ouvrir http://localhost:3001 |
| Colab : « Torch not compiled with CUDA enabled » | environnement sans GPU, ou l'installation a modifié PyTorch | Exécution > Déconnecter et supprimer l'environnement d'exécution, vérifier le GPU T4, tout relancer |

---

## Partie 12. Pour aller plus loin

| Sujet | Document (en anglais) |
|---|---|
| Chaque composant en détail, règles de synchronisation, glossaire | `docs/ARCHITECTURE.md` |
| Techniques des TP1 à TP4 et benchmark de recherche | `docs/TEXT_REPRESENTATIONS.md` |
| Jeux de données, licences, nettoyage | `docs/DATASETS.md` |
| Toutes les métriques et le reste du plan d'évaluation | `docs/EVALUATION.md` |
| Conception de la sécurité, limites, éthique | `docs/SAFETY.md` |
| Points d'accès de l'API et exemples | `docs/API.md` |
| Lancer les notebooks sur Colab | `docs/COLAB_GUIDE.md` |
| Design et organisation du code de l'interface web | `frontend/README.md` |
