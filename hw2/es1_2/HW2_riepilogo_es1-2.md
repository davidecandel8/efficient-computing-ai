# HW2: riepilogo Esercizi 1 e 2 (gatekeeper)

## 1. Contesto

L'HW2 costruisce un monitor temperatura/umidità sulla Raspberry Pi 4 controllato a voce, con inferenza **a due stadi**:

1. un **gatekeeper** minuscolo (CNN 1D) guarda ogni frase trascritta e calcola `p_supp = softmax(z)[1]`;
2. se `p_supp < τ` la frase è classificata `unknown` (uscita anticipata);
3. se `p_supp ≥ τ` passa al TinyBERT (intent classifier a 5 classi).

Latenza attesa: `L_e2e(τ) = L_gate + r(τ) · L_clf`, dove `r(τ)` è la frazione di frasi inoltrate al TinyBERT.

Gli Esercizi 1 e 2 riguardano solo il gatekeeper: addestrarlo, esportarlo in ONNX, quantizzarlo e sceglierne la versione migliore.

## 2. Esercizio 1: training ed export

**Modello** (`TinyGatekeeperNet`, non modificabile): embedding congelato di TinyBERT (30522×312) → proiezione lineare 312→32 → Conv1d (32→64, kernel 3) + ReLU → doppio pooling (media e massimo mascherati) → MLP 128→64→2. Parametri addestrabili: 24.610.

**Cosa abbiamo fatto** (`HW2-Gatekeeper-Training.ipynb`, eseguito su Deepnote):
- `GatekeeperDataset` che legge i JSONL (800 train, 200 test) e tokenizza con padding a 64;
- training con AdamW (lr 2e-3, 15 epoche, batch 16, seed 42) e cross-entropy;
- export in `results/gatekeeper_fp32.onnx` (opset 17, assi dinamici);
- verifica che l'accuracy ONNX coincida con quella PyTorch (`assert`).

**Problema incontrato:** un `KeyError: 'disable_cloud'` al primo avvio, causato da file dati sbagliati su Deepnote (etichette a 5 classi invece di `supported`/`other`). Risolto ricaricando i file giusti.

**Risultati** (cella 6 e cella 9 del notebook):

| Metrica | Valore |
|---|---|
| Train accuracy PyTorch | 100,00 % |
| Test accuracy PyTorch | 94,50 % |
| Test accuracy ONNX FP32 (con padding) | 94,50 % |
| Test accuracy ONNX FP32 (senza padding, come sulla Pi) | 94,50 % |

Nota: durante il training l'accuracy sul test oscilla tra 90,5 % e 95 %. Il 94,50 % è quella dell'ultima epoca (15).

## 3. Esercizio 2: ispezione e quantizzazione

### 3.1 Ispezione del grafo FP32
- L'embedding (`Gather`, 30522×312) è **36,327 MiB su 36,42 totali: il 99,7 %** dei parametri.
- Proiezione, Conv e MLP pesano insieme circa 0,1 MiB.
- Il calcolo è minuscolo: circa 153.000 MAC per una frase di 9 token.

### 3.2 Tre schemi PTQ
| Schema | Cosa quantizza | Note |
|---|---|---|
| 4-bit weight-only (`MatMulNBitsQuantizer`) | Solo i `MatMul` | Richiede la conversione a **opset 21** (`onnx.version_converter.convert_version(model, 21)`), aggiunta dopo la rilettura della consegna |
| Dynamic 8-bit (`quantize_dynamic`) | `Gather`, `MatMul`, `Gemm` | `Conv` esclusa (poco supportata in dinamico) |
| Static 8-bit (QDQ, `quantize_static`) | Pesi e attivazioni | Calibrazione su 200 frasi del training |

### 3.3 Profilo sulla Raspberry Pi 4
Comando (uno per modello, stessa frase, `--repeat 100` come richiesto):

```bash
python3 profile_onnx_runtime.py "Start sending measurements to cloud storage." --model-dir result --onnx-path <modello>.onnx --repeat 100
```

Lo script misura 100 volte `session.run` sulla stessa frase e riporta la **mediana**. Non include caricamento del modello, inizializzazione della sessione e tokenizzazione. La RAM è il massimo di `mem_arena_held` nel trace (memoria dell'allocatore CPU di ORT, **senza** i pesi del modello). La riga `Intent:` stampata è priva di significato per il gatekeeper: usa il `labels.json` a 5 classi.

## 4. Tabelle (valori in MB, 1 MB = 10⁶ byte)

### Tabella 1: FP32

| Voce | Valore | Fonte |
|---|---|---|
| PyTorch Train Accuracy (%) | 100,00 | Notebook, cella 6 |
| PyTorch Test Accuracy (%) | 94,50 | Notebook, cella 6 |
| ONNX FP32 Test Accuracy (%) | 94,50 | Notebook, cella 9 |
| ONNX FP32 Storage Size (MB) | 38,19 | 38.192.738 byte, profilo Pi |
| ONNX FP32 Median Latency on RPi 4 (ms) | 0,810 | Profilo Pi |
| ONNX FP32 Peak RAM on RPi 4 (MB) | 1,13 | 1.125.412 byte, profilo Pi |

### Tabella 2: PTQ

| Variante | Acc. (%) | Δ vs FP32 (pp) | Storage (MB) | Latenza (ms) | RAM (MB) |
|---|---|---|---|---|---|
| FP32 | 94,50 | 0,00 | 38,19 | 0,810 | 1,13 |
| 4-bit weight-only | 93,50 | −1,00 | 38,16 | 0,776 | 1,09 |
| Dynamic 8-bit | 94,50 | 0,00 | 9,57 | 0,915 | 1,07 |
| Static 8-bit | 95,00 | +0,50 | 9,56 | 1,383 | 1,08 |

Origine dei dati:

| Colonna | Origine |
|---|---|
| Accuracy e Δ | Cella 12 del notebook (ONNX Runtime sul test set, 200 frasi) |
| Storage | Byte stampati dallo script sulla Pi: 38.192.738 / 38.160.749 / 9.573.588 / 9.559.959 |
| Latenza | `Inference median` dello script, 100 inferenze |
| RAM | `ORT CPU arena held` dello script: 1.125.412 / 1.090.596 / 1.068.532 / 1.075.016 byte |

## 5. Interpretazione e scelta

**Il peso del modello è tutto nell'embedding.** Di conseguenza:
- **4-bit:** quantizza solo `MatMul`. L'unico `MatMul` del grafo è la proiezione (38 KB). Il `Gather` resta FP32, quindi lo storage non scende (38,16 MB) e si perde 1 pp di accuracy.
- **Dynamic e Static 8-bit:** quantizzano il `Gather` e riducono il file di circa 4× (38,19 → circa 9,57 MB) senza perdere accuracy.

**La latenza dipende dal numero di nodi, non dal calcolo.** Ogni nodo costa circa 0,02–0,06 ms, anche quelli senza aritmetica (`Cast`, `Clip`, `Unsqueeze`), mentre il calcolo totale è di circa 153k MAC:
- **Static 8-bit** aggiunge 12 `QuantizeLinear` e 21 `DequantizeLinear` e usa operatori `QLinear*`: 1,383 ms, il più lento.
- **Dynamic 8-bit** aggiunge pochi nodi (`DynamicQuantizeLinear`, `Mul`, `Cast`): 0,915 ms, circa 0,1 ms sopra FP32.
- **4-bit** non aggiunge nodi: 0,776 ms, equivalente a FP32 con questo rumore.

**Scelta: Dynamic 8-bit.** Riduzione di circa 4× dello storage con accuracy invariata, latenza di poco superiore a FP32 e trascurabile rispetto al TinyBERT. Static ha lo stesso storage ma è molto più lento; 4-bit non riduce lo storage. Nel notebook `CHOSEN = DYN_PATH` (cella 15) produce `results/gatekeeper_opt.onnx`.

## 6. Limiti e cose da verificare

1. **Rumore di misura.** Le latenze sono sotto 1,4 ms e il Dynamic ha una deviazione standard alta (1,77 ms, pochi picchi). Il profilo FP32 è stato eseguito in una sessione diversa dagli altri tre (14:31 contro 15:10–15:12). Conviene ripetere FP32 e Dynamic 2–3 volte nella stessa sessione.
2. **Differenze piccole.** 4-bit (0,776 ms) e FP32 (0,810 ms) non sono distinguibili; l'accuracy ha differenze di 1–2 frasi su 200.
3. **`gatekeeper_opt.onnx`.** Va scaricato da Deepnote e copiato sulla Pi: serve agli Esercizi 4 e 5.

## 7. Stato

| Esercizio | Stato |
|---|---|
| 1. Training/export gatekeeper | Codice e misure completi; Tabella 1 da riportare nel `.tex` |
| 2. Quantizzazione gatekeeper | Codice e misure completi; scelta Dynamic 8-bit; Tabella 2 e motivazione da riportare nel `.tex` |
| 3. Intent classifier | Da fare |
| 4. E2E | Da fare (dipende da 2 e 3) |
| 5. `voice_monitor.py` | Da fare |
| Report e zip | Da fare |
