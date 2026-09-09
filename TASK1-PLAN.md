# Guida di progetto — Task 1: BPTT troncato batch-wise per RT-KalmanNet

## Contesto e obiettivo

Il professore ha chiesto di applicare BPTT al training di RT-KalmanNet (`README.txt`, Task 1) e ha indicato la strada in uno scambio di mail: **vettorizzare `robust_kalman.py`** per supportare nativamente un batch di traiettorie (Opzione 2, scelta rispetto a un semplice accumulo sequenziale della loss — Opzione 1, scartata). Ha poi validato la formulazione matematica esatta in `TASK1-MATHVIEW.pdf`. Questa guida traduce quella specifica, passo per passo, in modifiche concrete a **3 file soli** della codebase esistente, con la corrispondenza matematica esplicitata ad ogni passaggio, così da poter essere condivisa e verificata dal gruppo prima dell'implementazione.

**Stato: guida di pianificazione. Nessuna riga di codice del progetto è ancora stata modificata.**

## 0. Richiamo della specifica matematica (`TASK1-MATHVIEW.pdf`)

- Dataset `D = {(Y_i, X_i)}`, `M` traiettorie in un mini-batch, ogni traiettoria di lunghezza `T` divisa in `K = ⌊T/K1⌋` chunk di lunghezza `K1`.
- Loss sul chunk `c`, mediata sul mini-batch: `L_{k,c}(Θ) = 1/(M·K1) · Σ_{i=1}^{M} Σ_{t∈T_c} ‖x̂_{t|t}^(i)(Θ) − x_t^(i)‖² + γ‖Θ‖²`
- Gradiente: `∂L_{k,c}/∂Θ = 2/(M·K1) · Σ_i Σ_{t∈T_c} (x̂_{t|t}^(i) − x_t^(i)) · ∂x̂_{t|t}^(i)/∂Θ + 2γΘ`
- **Execution summary** (procedura da seguire alla lettera): per ogni mini-batch k: (1) calcola la loss del primo chunk c=1, (2) backward + update di Θ, (3) prosegui sui chunk successivi c=2..K **dello stesso batch**, passando avanti lo **stato detached** (gradiente troncato tra un chunk e l'altro, intatto all'interno dello stesso chunk), prima di passare al mini-batch successivo.

Punto chiave da tenere a mente in ogni step seguente: **"detached tra chunk, intatto dentro il chunk"** è l'unica vera regola di BPTT troncato da rispettare: tutto il resto (batching, vettorizzazione) serve solo a poterla eseguire su M traiettorie insieme invece che una alla volta.

---

## STEP 1 — Vettorizzare `RobustKalmanPY/robust_kalman.py`

Questo è il file su cui si concentra la maggior parte del lavoro, perché è quello che il professore ha esplicitamente chiesto di rendere "batch-native".

### 1.1 Aggiungere la dimensione di batch `B` ai buffer di stato

**Oggi** (`__init__`, righe 38-61): i buffer sono allocati con shape fissa a 2 dimensioni, per una singola traiettoria:
```python
self.Xrekf = torch.zeros(self.n, self.T+1, ...)   # [n, T+1]
self.V     = torch.zeros(self.n, self.n, self.T+1) # [n, n, T+1]
self.V_prev = 1e-3*torch.eye(2,2)                  # hard-coded 2x2/3x3
self.A = torch.zeros(self.n, self.n, self.T)
self.C = torch.zeros(self.p, self.n, self.T)
self.G = torch.zeros(self.n, self.p, self.T)
self.th = torch.zeros(self.T)
```

**Da fare**: aggiungere una dimensione batch `B` in testa a ciascun tensore, e allocarli **dentro `fnREKF`** (non più in `__init__`) in base alla shape effettiva dei dati passati, perché — a differenza di oggi — `fnREKF` verrà chiamata più volte con lunghezze diverse (l'intera sequenza T per i benchmark, un chunk K1 durante il training):
```python
Xrekf = torch.zeros(B, self.n, T_len+1, ...)   # [B, n, T_len+1]
V     = torch.zeros(B, self.n, self.n, T_len+1)
V_prev = V_init if V_init is not None else 1e-3*torch.eye(self.n).expand(B, self.n, self.n).clone()
A = torch.zeros(B, self.n, self.n, T_len)
C = torch.zeros(B, self.p, self.n, T_len)
G = torch.zeros(B, self.n, self.p, T_len)
th = torch.zeros(B, T_len)
```
**Corrispondenza matematica**: `B` è esattamente `M` del PDF (traiettorie del mini-batch elaborate in parallelo). `T_len` è `K1` durante il training a chunk, oppure `T` durante l'uso non-troncato (benchmark REKF puro).

### 1.2 Vettorizzare i prodotti matriciali (guadagno di Kalman, covarianza)

**Oggi** (righe 134-155), moltiplicazioni matriciali 2D con `@`:
```python
L = self.V_prev @ Ct.T @ torch.linalg.solve(Ct @ self.V_prev @ Ct.T + self.R, torch.eye(self.p))
P = A_t @ self.V_prev @ A_t.T - A_t @ self.V_prev @ Ct.T @ torch.linalg.solve(...) @ Ct @ self.V_prev @ A_t.T + self.Q
```

**Da fare**: sostituire ogni `@` con `torch.bmm` (batched matrix multiply — stessa identica operazione, solo con una dimensione batch davanti) e ogni trasposizione `.T` con `.transpose(-2,-1)`; `torch.linalg.solve` supporta già il batch via broadcasting, quindi resta invariato a parte le shape in ingresso:
```python
Ct_T = Ct.transpose(-2, -1)                                   # [B,n,p]
S = torch.bmm(Ct, torch.bmm(V_prev, Ct_T)) + R                # [B,p,p]
L = torch.bmm(V_prev, torch.bmm(Ct_T, torch.linalg.solve(S, I_p)))
P = torch.bmm(A_t, torch.bmm(V_prev, A_t.transpose(-2,-1))) \
    - torch.bmm(A_t, torch.bmm(V_prev, torch.bmm(Ct_T, torch.linalg.solve(S, torch.bmm(Ct, torch.bmm(V_prev, A_t.transpose(-2,-1))))))) \
    + Q
```
**Corrispondenza matematica**: nessuna — questa è la traduzione diretta delle equazioni del filtro (guadagno di Kalman, aggiornamento di covarianza) già presenti nel codice, semplicemente eseguite in parallelo su `B` traiettorie invece che su 1. La logica del filtro non cambia.

### 1.3 Vettorizzare `fnComputeTheta` (bisezione per θ)

**Oggi** (righe 95-111): bisezione scalare con `while`:
```python
while torch.abs(value) >= 1e-5:
    theta = 0.5*(t1+t2)
    value = trace(...) + log(det(...)) - self.c
    if value > 0: t2 = theta
    else: t1 = theta
```
Un `while` così non è vettorizzabile: elementi diversi del batch convergerebbero a iterazioni diverse, e un `if` scalare non può decidere per B elementi contemporaneamente.

**Da fare**: sostituire con un **numero fisso di iterazioni** (es. 50 — a dimezzamento dell'intervallo per 50 volte la precisione è ben oltre `1e-5`) e `torch.where` al posto di `if/else`:
```python
t1 = torch.zeros(B)
t2 = (1-1e-5) * (1.0 / max_eig(P_pred))          # [B], batched su tutto P_pred [B,n,n]
for _ in range(N_BISECT):                         # es. N_BISECT = 50
    theta = 0.5*(t1+t2)
    value = trace(solve(I - theta*P_pred, I) - I) + log(det(I - theta*P_pred)) - c
    cond = value > 0                              # [B] bool
    t2 = torch.where(cond, theta, t2)
    t1 = torch.where(~cond, theta, t1)
return theta
```
**Corrispondenza matematica**: `θ_t` è esattamente la variabile duale che compare nella formula `V = (P⁻¹ - θI)⁻¹` del REKF (non citata esplicitamente nel PDF di Task 1, ma è parte invariata del filtro REKF su cui si applica il BPTT). Non è un punto della specifica del PDF: è un vincolo tecnico per rendere l'intero filtro eseguibile in batch, condizione necessaria affinché il resto (chunking, backward per chunk) sia applicabile.

### 1.4 Vettorizzare i Jacobiani (`fnComputeJacobianF`/`fnComputeJacobianH`)

**Oggi** (righe 80-93): calcolo per una singola traiettoria, due varianti:
```python
if self.hard_coded:
    f_jac = torch.tensor([[...formula chiusa 2x2...]])
else:
    f_jac = torch.autograd.functional.jacobian(self.model.f, x_n_temp)
```
Nel notebook di training (cella 22) si usa **sempre `hard_coded=False`**, quindi il ramo da vettorizzare per primo è quello con `torch.autograd.functional.jacobian`.

**Da fare (scelta minimale, nessuna API nuova)**: mantenere invariata la riga `torch.autograd.functional.jacobian(self.model.f, x_n_temp[b])`, richiamandola in un semplice ciclo Python sulla dimensione di batch e impilando i risultati:
```python
f_jac = torch.stack([
    torch.autograd.functional.jacobian(self.model.f, x_n_temp[b])
    for b in range(B)
])   # -> [B, n, n]
```
Stessa cosa per `fnComputeJacobianH`. Per il ramo `hard_coded=True` (usato solo nel benchmark REKF puro, non nel training), si vettorizza la formula chiusa esistente indicizzando `x_n_temp[:, 0]`/`x_n_temp[:, 1]` invece di `x_n_temp[0]`/`x_n_temp[1]`, mantenendo la stessa espressione matematica.

**Corrispondenza matematica**: `A_t = ∂f/∂x` e `C_t = ∂h/∂x` sono le linearizzazioni EKF standard del filtro, invariate nella formula — cambia solo il fatto che vengono calcolate una volta per ciascuna delle `B` traiettorie invece che una sola volta. **Attenzione**: un singolo `jacobian` chiamato su un batch intero (`x_n_temp` di shape `[B,n]` passato direttamente) calcolerebbe erroneamente le derivate incrociate tra traiettorie diverse — per questo si itera esplicitamente su `b`, così ogni Jacobiano `[n,n]` dipende solo dalla propria traiettoria.

### 1.5 Estendere `fnREKF` per supportare il chunking esterno

**Oggi** (riga 114): `fnREKF(self, train: bool = False)` — processa sempre l'intera sequenza `self.y` di lunghezza `self.T`, ripartendo sempre dallo stato iniziale di default (`self.x0`, `V_prev` costante).

**Da fare**: aggiungere parametri opzionali (default = comportamento attuale, quindi retro-compatibile con l'uso non-chunked):
```python
def fnREKF(self, train=False, x_init=None, V_init=None, nn_hidden_init=None, T_len=None, y_override=None):
    y = y_override if y_override is not None else self.y      # [B,p,T_len]
    T_len = T_len if T_len is not None else self.T
    Xrekf_prev = x_init if x_init is not None else self.x0.expand(B, -1)
    V_prev = V_init if V_init is not None else 1e-3*torch.eye(self.n).expand(B, self.n, self.n).clone()
    if self.use_nn and nn_hidden_init is not None:
        self.nn.set_hidden(nn_hidden_init)
    # ... loop for i in range(T_len), identico nella struttura, con B aggiunto alle shape (vedi 1.1-1.4) ...
    return Xrekf, self.c_array, V, Xrekf[:, :, -1], V[:, :, :, -1], t
```
L'ultimo valore restituito (`Xrekf[:,:,-1]`, `V[:,:,:,-1]`, e — tramite `self.nn.previous_output` — lo stato della rete) è lo stato finale del chunk, da passare **detached** come `x_init`/`V_init`/`nn_hidden_init` al chunk successivo (Step 3).

**Corrispondenza matematica**: questa è la parte che implementa letteralmente il punto 3 dell'Execution Summary del PDF ("passa allo stato detached al chunk successivo") — `fnREKF` diventa "riprendibile" da uno stato arbitrario invece che sempre dall'inizio della traiettoria.

---

## STEP 2 — Correggere `KNet/RT_KalmanNet_nn.py`

Questo è il file con il bug più diretto rispetto alla richiesta del professore: oggi la rete non fa mai BPTT sulla propria memoria interna, nemmeno all'interno di un singolo chunk.

### 2.1 Rimuovere il detach automatico da `forward()`

**Oggi** (riga 68):
```python
self.previous_output = final_output.clone().detach().requires_grad_(False)  # disable backpropagation for this variable
```
Questa riga viene eseguita **ad ogni chiamata di `forward`**, cioè ad ogni singolo timestep — quindi il feedback ricorrente della rete (che porta il valore di c del passo precedente) non è mai collegato al grafo dei gradienti, nemmeno per due passi consecutivi.

**Da fare**: rimuovere il `.detach()` da qui:
```python
self.previous_output = final_output   # resta nel grafo autograd
```

### 2.2 Aggiungere un metodo `set_hidden(h)`

Il controllo di quando "tagliare" il gradiente si sposta dalla rete al training loop (che sa quando inizia un nuovo chunk):
```python
def set_hidden(self, h=None):
    self.previous_output = h if h is not None else torch.zeros(1, self.previous_output.size(-1))
```
Chiamato dal training loop con `h.detach()` all'inizio di ogni chunk successivo al primo (Step 3), o senza argomenti (zeri) all'inizio di un nuovo mini-batch.

**Corrispondenza matematica**: implementa, per la parte di stato interno della rete, la stessa regola "detached tra chunk, intatto dentro il chunk" già descritta per lo stato del filtro (Step 1.5) — la rete è parte di `Θ` nel senso che i suoi pesi vengono aggiornati, ma `previous_output` è uno **stato ricorrente**, non un parametro, e va trattato come `x̂` e `V`: propagato ma con gradiente troncato ai confini di chunk.

---

## STEP 3 — Riscrivere il training loop in `main_Robust_KNet.ipynb` (celle 22-24)

### 3.1 Parametri

```python
M = args.n_batch      # riuso di un parametro già esistente in config.py, oggi non usato da questo loop
K1 = 20                # lunghezza del chunk, definito localmente nella cella (nessun tocco a config.py)
K = args.T // K1       # numero di chunk per traiettoria
```

### 3.2 Generazione dati batched

Oggi si genera una traiettoria alla volta (`args.N_E = 1`). Basta cambiare questo parametro per ottenere direttamente un tensore batched, senza toccare `Simulations/utils.py`/`Extended_sysmdl.py` (già compatibili):
```python
args.N_E = M
train_input, train_target, ... = DataGen(args, sys_model, ...)   # train_input: [M, p, T]
```

### 3.3 Doppio loop mini-batch → chunk

```python
for k in range(n_mini_batches):
    y_batch, target_batch = <genera/seleziona M traiettorie>      # [M,p,T], [M,n,T]
    x_init, V_init, h_init = None, None, None                     # reset a inizio mini-batch

    for c in range(K):
        y_chunk = y_batch[:, :, c*K1:(c+1)*K1]
        target_chunk = target_batch[:, :, c*K1:(c+1)*K1]

        optimizer.zero_grad()
        RT_KalmanNet.nn.set_hidden(h_init)
        Xhat, c_arr, V_final, x_final, V_last, _ = RT_KalmanNet.fnREKF(
            train=True, x_init=x_init, V_init=V_init, T_len=K1, y_override=y_chunk
        )
        loss = criterion(Xhat[:, :, :K1], target_chunk)  # nn.MSELoss(reduction='mean') = 1/(M*K1) * Σ...
        loss.backward()          # NIENTE retain_graph=True: ogni chunk è un grafo indipendente
        optimizer.step()

        # stato per il chunk successivo, DETACHED (Execution Summary, punto 3)
        x_init = x_final.detach()
        V_init = V_last.detach()
        h_init = RT_KalmanNet.nn.previous_output.detach()
```
Da rimuovere: `retain_graph=True` (non più necessario, un grafo per chunk) e `torch.autograd.set_detect_anomaly(True)` (era solo debug, non richiesto dalla specifica).

**Corrispondenza matematica**: questo loop implementa punto per punto l'Execution Summary del PDF — `loss` corrisponde esattamente a `L_{k,c}(Θ)` (la media di `nn.MSELoss` su tutti gli elementi `[M,n,K1]` è aritmeticamente `1/(M·K1)·Σ_i Σ_t`), un `backward()+step()` per ogni `c`, stato `detached` passato al chunk successivo, reset ad ogni nuovo `k`.

### 3.4 Adattare le celle di plotting di `c_t` (celle 27-28)

`c_array` passa da lista di scalari a lista di tensori `[B]` per timestep → si sceglie l'indice di una traiettoria del batch (es. `c_array[t][0]`) per il plot, stessa logica di prima con un'indicizzazione in più.

---

## STEP 4 — Verifica end-to-end (da fare prima di considerare il task concluso)

1. **Test di regressione con B=1**: eseguire `fnREKF` vettorizzata su una singola traiettoria (`B=1`, `T_len=T`, nessun chunking) e confrontare l'output (`Xrekf`, `V`, `θ`) con quello prodotto dalla versione originale non vettorizzata sulla stessa traiettoria/stessi dati — devono coincidere numericamente (entro tolleranza numerica standard, es. `1e-5`). Questo isola eventuali errori di vettorizzazione da eventuali effetti del chunking.
2. **Verifica della bisezione a iterazioni fisse**: su un paio di matrici `P` di test, confrontare il `θ` ottenuto con 50 iterazioni fisse rispetto al `θ` ottenuto dal `while` originale a convergenza — deve coincidere entro `1e-5`.
3. **Verifica shape dei Jacobiani batched**: confermare che l'output di `fnComputeJacobianF/H` abbia shape `[B,n,n]`/`[B,p,n]` e che, per un batch di traiettorie diverse tra loro, il risultato per l'elemento `b` dipenda solo dalla traiettoria `b` (nessun termine incrociato).
4. **Il benchmark REKF puro (cella 18, `use_nn=False`) deve restare eseguibile invariato**, passando `B=1` o `B=N_T` (nessuna chunking, nessun training coinvolto) — verifica che i parametri opzionali aggiunti a `fnREKF` non rompano l'uso esistente.
5. **Training end-to-end**: lanciare il nuovo loop mini-batch × chunk per poche iterazioni e verificare che la loss diminuisca in modo sensato (nessun `NaN`, nessuna esplosione del gradiente) — segnale che il grafo autograd per chunk è costruito correttamente.

---

## Cosa NON viene toccato

`Simulations/utils.py`, `Extended_sysmdl.py`, `Synthetic_NL_model/parameters.py`, `config.py`, architettura/numero di layer della rete (`RT_KalmanNet_nn`), il ramo REKF "puro" del notebook (cella 18) — resta eseguibile com'è grazie alla retro-compatibilità dei nuovi parametri opzionali di `fnREKF`.

## Nota

Questa è una guida di pianificazione, pronta per essere discussa con i colleghi. Nessuna riga di codice del progetto viene scritta finché non la confermi.
