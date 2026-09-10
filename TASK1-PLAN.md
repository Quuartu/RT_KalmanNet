# Guida di progetto — Task 1: BPTT troncato batch-wise per RT-KalmanNet

## Contesto e obiettivo

Il professore ha chiesto di applicare BPTT al training di RT-KalmanNet (`README.txt`, Task 1) e ha indicato la strada in uno scambio di mail: **vettorizzare `robust_kalman.py`** per supportare nativamente un batch di traiettorie (Opzione 2, scelta rispetto a un semplice accumulo sequenziale della loss — Opzione 1, scartata). Ha poi validato la formulazione matematica esatta in `TASK1-MATHVIEW.pdf`. Questa guida traduce quella specifica, passo per passo, in modifiche concrete a **3 file soli** della codebase esistente, con la corrispondenza matematica esplicitata ad ogni passaggio, così da poter essere condivisa e verificata dal gruppo prima dell'implementazione.

**Stato: guida di pianificazione, aggiornata dopo verifica tecnica (esecuzione reale di test diagnostici sul codice attuale). Nessuna riga di codice del progetto è ancora stata modificata.** Questa revisione incorpora esclusivamente le modifiche verificate come necessarie per rendere il Task 1 eseguibile e realmente addestrabile, a scope minimo: nessun refactoring, nessuna correzione di bug non attivati dall'esperimento, nessun miglioramento generale della codebase.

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

**Verificato**: [ESEGUITO] formule L,P batched confrontate con un loop trajectory-by-trajectory sulle formule 2D originali — risultati numericamente identici (B=3, matrici SPD casuali). Broadcasting di `Q`,`R`,`I` (tenuti non-batched, `[n,n]`/`[p,p]`) funziona correttamente con `torch.linalg.solve`.

### 1.3 Vettorizzare `fnComputeTheta` (bisezione per θ) — e ripristinare il gradiente verso `c` (REQUIRED, blocker principale)

**Oggi** (righe 95-111): bisezione scalare con `while`:
```python
while torch.abs(value) >= 1e-5:
    theta = 0.5*(t1+t2)
    value = trace(...) + log(det(...)) - self.c
    if value > 0: t2 = theta
    else: t1 = theta
```
Un `while` così non è vettorizzabile: elementi diversi del batch convergerebbero a iterazioni diverse, e un `if` scalare non può decidere per B elementi contemporaneamente.

**Da fare (parte 1 — batching dell'esecuzione)**: sostituire con un **numero fisso di iterazioni** (es. 50 — a dimezzamento dell'intervallo per 50 volte la precisione è ben oltre `1e-5`) e `torch.where` al posto di `if/else`:
```python
t1 = torch.zeros(B)
t2 = (1-1e-5) * (1.0 / max_eig(P_pred))          # [B], batched su tutto P_pred [B,n,n]
for _ in range(N_BISECT):                         # es. N_BISECT = 50
    theta = 0.5*(t1+t2)
    value = trace(solve(I - theta*P_pred, I) - I) + log(det(I - theta*P_pred)) - c
    cond = value > 0                              # [B] bool
    t2 = torch.where(cond, theta, t2)
    t1 = torch.where(~cond, theta, t1)
```

**Attenzione — verificato con test reale, questa sola sostituzione NON basta.** `if/else`→`torch.where` vettorizza l'esecuzione ma non crea alcuna dipendenza differenziabile tra `c` e `theta`: è stato verificato eseguendo il modello reale (`RobustKalman`+`RT_KalmanNet_nn`, dati sintetici) che, con questa sola modifica, `loss.backward()` non lancia eccezioni ma **tutti** i parametri di `RT_KalmanNet.nn` restano con `grad=None` — la NN non riceve alcun segnale di training. La causa: sia con `if/else` sia con `torch.where`, `c` entra nel calcolo solo dentro un confronto booleano (`value>0`), che per costruzione stacca il grafo autograd, indipendentemente da come è scritto il branching. Senza intervenire su questo, l'intero Task 1 addestrerebbe una rete che non riceve mai gradiente.

**Da fare (parte 2 — ripristinare il canale `c → theta`, REQUIRED)**: la bisezione resta il metodo usato per ottenere il valore numerico di `theta` — non viene sostituita con un altro root solver. Definendo `M(θ) = I - θP`, la bisezione risolve implicitamente:
```text
F(theta, P, c) = tr(M⁻¹ - I) + log(det(M)) - c ≈ 0        (a convergenza)
```
Dopo la bisezione batched sopra, si aggiunge una **correzione differenziabile inline di un solo passo** (nessuna `torch.autograd.Function`, nessuna infrastruttura nuova — la modifica minima verificata):
```python
theta_bis = theta                                    # valore prodotto dalla bisezione sopra, non toccato
I = torch.eye(n)
M = I - theta_bis.view(B,1,1) * P.detach()           # punto di linearizzazione: theta_bis e P fissi/detached
Minv = torch.linalg.solve(M, I)

def bt(X):                                            # traccia batched: [B,n,n] -> [B]
    return torch.diagonal(X, dim1=-2, dim2=-1).sum(-1)

dF_dtheta = bt(torch.bmm(Minv, Minv) @ P.detach() - Minv @ P.detach())   # tr[(M^-2 - M^-1)P], per traiettoria
F_val = bt(Minv - I) + torch.logdet(M) - c            # [B] — solo qui `c` resta collegato al grafo
theta = theta_bis - F_val / dF_dtheta                 # sostituisce il `theta` restituito dalla bisezione
```
**Corrispondenza matematica**: per il teorema della funzione implicita, da `F(theta,P,c)=0` segue `dtheta/dc = -(∂F/∂c)/(∂F/∂theta)`. Qui `∂F/∂c = -1` (termine lineare) e `∂F/∂theta = tr[(M⁻²-M⁻¹)P]` (derivando `tr(M⁻¹)` e `log(det M)` rispetto a `θ`, con `dM/dθ=-P`), quindi `dtheta/dc = 1/(∂F/∂theta)`. La correzione di Newton a un passo `theta - F/(∂F/∂theta)` restituisce esattamente questa derivata attraverso il termine esplicito `-c`, e **preserva numericamente `theta` entro la tolleranza già usata dalla bisezione** (non formalmente identico: `F≈0` a convergenza, non zero esatto — la correzione è numericamente trascurabile ma non nulla). Non introduce un nuovo root-solver né cambia il criterio di arresto della bisezione originale.

**Verificato**: [ESEGUITO] test isolato su 5 coppie `(P,c)` casuali — `dtheta/dc` coerente con le differenze finite (riferimento a tolleranza stretta) entro 1% di errore relativo; [ESEGUITO] test end-to-end sul modello reale — tutti i parametri di `RT_KalmanNet.nn` (incluso `output_layer.weight/bias`) ricevono gradiente non-nullo dopo `loss.backward()`, a condizione che sia applicato anche il fix del punto 1.7 (buffer `A`/`C`/`V`).

### 1.4 Vettorizzare le feature F1-F4 e l'output della NN (`self.c`) (REQUIRED)

**Oggi** (righe 158-177 di `fnREKF`): le feature sono vettori 1D concatenati con `dim=0`:
```python
self.f1 = self.y[:,i] - self.y_prev
self.f2 = self.y[:, i] - hn
self.f3 = self.Xn[:,i] - self.Xn_prev
self.f4 = self.Xn[:, i] - self.Xrekf_prev
...
input_features = torch.cat([self.f1, self.f2, self.f3, self.f4], dim=0)   # mode 3, quella usata nel training (cella 22)
...
self.c = self.nn(input_features)
```

Con batch, `self.y[:,:,i]`/`self.Xn[:,:,i]` hanno shape `[B,p]`/`[B,n]`, quindi `f1,f2` diventano `[B,p]` e `f3,f4` diventano `[B,n]`.

**Da fare**: concatenazione lungo la feature dimension, e squeeze dell'output della rete:
```python
input_features = torch.cat([self.f1, self.f2, self.f3, self.f4], dim=1)   # [B, p+p+n+n]
...
self.c = self.nn(input_features).squeeze(-1)   # [B,1] -> [B]
```
**Perché è REQUIRED**: verificato che con `dim=0` le B traiettorie verrebbero impilate lungo la dimensione sbagliata invece che lungo le feature — con `input_feat_mode=3` (quella usata nel notebook, cella 22) questo produce uno shape mismatch diretto con l'input della FCL. Verificato inoltre che senza `squeeze(-1)`, l'output `[B,1]` della NN sottratto da un termine batched `[B]` dentro `fnComputeTheta` broadcasta silenziosamente a `[B,B]`, mescolando la bisezione di traiettorie diverse tra loro — violazione diretta dell'indipendenza tra le M traiettorie del mini-batch richiesta dal metodo.

**Non modificato in Task 1**: il bug preesistente nella formula di `input_size_fcl` per `input_feat_mode==2` (oggi `p+p+n`, dovrebbe essere `p+2n`) — quella modalità non è mai usata nell'esperimento (si usa `input_feat_mode=3`). **OUT OF SCOPE — leave unchanged.**

### 1.5 Broadcasting di `theta` nell'update di V (REQUIRED)

**Oggi** (righe 183-185):
```python
self.V[:, :, i + 1] = torch.linalg.solve(
    torch.linalg.solve(P, torch.eye(self.n)) - self.th[i] * torch.eye(self.n), torch.eye(self.n))
self.V_prev = self.V[:, :, i + 1]
```

**Da fare**: con `theta` batched shape `[B]`, il prodotto diretto `theta * torch.eye(n)` fallisce a runtime (shape mismatch, verificato). Va scritto:
```python
I = torch.eye(self.n)
V[:, :, i+1] = torch.linalg.solve(
    torch.linalg.solve(P, I) - theta.view(B,1,1) * I, I)
V_prev = V[:, :, i+1]
```
**Corrispondenza matematica**: nessuna — è lo stesso identico aggiornamento `V = (P⁻¹ - θI)⁻¹` del REKF, eseguito in parallelo su B traiettorie; il reshape serve solo a combinare correttamente uno scalare per traiettoria (`theta[b]`) con una matrice identità `[n,n]` comune a tutte.

### 1.6 Vettorizzare i Jacobiani (`fnComputeJacobianF`/`fnComputeJacobianH`)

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
Stessa cosa per `fnComputeJacobianH`. Per il ramo `hard_coded=True` (usato solo nel benchmark REKF puro, non nel training), si vettorizza la formula chiusa esistente indicizzando `x_n_temp[:, 0]`/`x_n_temp[:, 1]` invece di `x_n_temp[0]`/`x_n_temp[1]`, mantenendo la stessa espressione matematica — nessun'altra modifica a quel ramo.

**Corrispondenza matematica**: `A_t = ∂f/∂x` e `C_t = ∂h/∂x` sono le linearizzazioni EKF standard del filtro, invariate nella formula — cambia solo il fatto che vengono calcolate una volta per ciascuna delle `B` traiettorie invece che una sola volta. **Attenzione**: un singolo `jacobian` chiamato su un batch intero (`x_n_temp` di shape `[B,n]` passato direttamente) calcolerebbe erroneamente le derivate incrociate tra traiettorie diverse — per questo si itera esplicitamente su `b`, così ogni Jacobiano `[n,n]` dipende solo dalla propria traiettoria.

**Non modificato in Task 1**: `create_graph=False` (il default già usato oggi da entrambe le chiamate) resta invariato. Questo rende il gradiente attraverso `A_t`/`C_t` incompleto (non propaga la derivata attraverso il guadagno di Kalman L), ma non lo azzera — il canale di gradiente stato-a-stato tramite il termine diretto `Xrekf_prev`/`f(Xn)` resta comunque presente, ed è la stessa approssimazione già usata dal codice originale prima di Task 1. **`create_graph=True` → OUT OF SCOPE, leave unchanged.**

### 1.7 Buffer `A`, `C`, `V`: `.clone()` prima dell'assegnazione in-place (REQUIRED)

**Oggi**: `self.A`, `self.C`, `self.V` sono buffer preallocati e vengono aggiornati in-place ad ogni timestep (`self.A[:,:,i] = ...`, `self.C[:,:,i] = ...`, `self.V[:,:,i+1] = ...`) **senza** il `.clone()` che il codice fa già invece per `self.Xrekf` (riga 150: `self.Xrekf = self.Xrekf.clone()` immediatamente prima dell'assegnazione).

**Perché è REQUIRED**: verificato end-to-end sul modello reale che, una volta ripristinato il canale di gradiente `c→theta` (STEP 1.3), il `backward()` su un chunk di più di 2 timestep fallisce con:
```text
RuntimeError: one of the variables needed for gradient computation
has been modified by an inplace operation
```
La causa: scrivere in-place su una fetta di `self.A`/`self.C`/`self.V` incrementa la versione dell'intero tensore, invalidando le fette che autograd ha salvato nei timestep precedenti dello stesso chunk. Senza questo fix, il `backward()` multi-timestep richiesto dal punto 5 del metodo ("nessun detach tra timestep dello stesso chunk") non completa per un chunk di lunghezza realistica (K1=20 nel piano) — il training si romperebbe con un errore già dal terzo timestep di ogni chunk.

**Da fare**: applicare esattamente lo stesso pattern già presente per `Xrekf`, senza altra ristrutturazione dei buffer:
```python
self.A = self.A.clone()
self.A[:, :, i] = self.fnComputeJacobianF(self.Xn[:, i])
...
self.C = self.C.clone()
self.C[:, :, i] = self.fnComputeJacobianH(self.Xrekf_prev)
...
self.V = self.V.clone()
self.V[:, :, i + 1] = torch.linalg.solve(...)
```
Nessuna sostituzione dei buffer con liste o altre strutture: solo la riga `.clone()` immediatamente prima di ciascuna assegnazione in-place, come già fatto per `Xrekf`.

**Verificato**: [ESEGUITO] con questo fix + STEP 1.3, `backward()` completa correttamente su chunk di T=3 e T=6 timestep, e tutti i parametri di `RT_KalmanNet.nn` ricevono gradiente non-nullo.

### 1.8 Estendere `fnREKF` per supportare il chunking esterno

**Oggi** (riga 114): `fnREKF(self, train: bool = False)` — processa sempre l'intera sequenza `self.y` di lunghezza `self.T`, ripartendo sempre dallo stato iniziale di default (`self.x0`, `V_prev` costante).

**Da fare**: aggiungere parametri opzionali (default = comportamento attuale, quindi retro-compatibile con l'uso non-chunked):
```python
def fnREKF(self, train=False, x_init=None, V_init=None, nn_hidden_init=None, T_len=None, y_override=None):
    y = y_override if y_override is not None else self.y      # [B,p,T_len]
    T_len = T_len if T_len is not None else self.T
    Xrekf_prev = x_init if x_init is not None else self.x0.expand(B, -1)
    V_prev = V_init if V_init is not None else 1e-3*torch.eye(self.n).expand(B, self.n, self.n).clone()
    if self.use_nn and nn_hidden_init is not None:
        self.nn.set_hidden(nn_hidden_init, B=B)
    # ... loop for i in range(T_len), identico nella struttura, con B aggiunto alle shape (vedi 1.1-1.7) ...
    return Xrekf, self.c_array, V, Xrekf[:, :, -1], V[:, :, :, -1], t
```
L'ultimo valore restituito (`Xrekf[:,:,-1]`, `V[:,:,:,-1]`, e — tramite `self.nn.previous_output` — lo stato della rete) è lo stato finale del chunk, da passare **detached** come `x_init`/`V_init`/`nn_hidden_init` al chunk successivo (Step 3).

**Corrispondenza matematica**: questa è la parte che implementa letteralmente il punto 3 dell'Execution Summary del PDF ("passa allo stato detached al chunk successivo") — `fnREKF` diventa "riprendibile" da uno stato arbitrario invece che sempre dall'inizio della traiettoria.

---

## STEP 2 — Correggere `KNet/RT_KalmanNet_nn.py`

Questo è il file con il bug più diretto rispetto alla richiesta del professore: oggi la rete non fa mai BPTT sulla propria memoria interna, nemmeno all'interno di un singolo chunk — e oggi il forward non è comunque eseguibile con un batch reale di traiettorie.

### 2.1 Rendere `forward()` realmente batch-native (REQUIRED)

**Oggi** (righe 39, 52-57):
```python
self.previous_output = torch.zeros(1,output_size_DNN)
...
x = torch.reshape(x, (x.size()[0],1))
self.previous_output = torch.reshape(self.previous_output, (self.previous_output.size()[0],1))
x_combined = torch.cat((x, self.previous_output), dim=0)
x_combined = torch.squeeze(x_combined)
```

**Perché è REQUIRED**: verificato eseguendo il forward reale con un input batched `[B, input_size_fcl]` (B=3): `RuntimeError` immediato sulla riga di reshape. La causa è che oggi `x.size()[0]` viene usato come se fosse la dimensione delle feature — corretto solo perché l'input non-batched è oggi un vettore 1D senza dimensione di batch. Con un vero batch, `x.size()[0]` diventa B, non le feature, e il reshape a colonna perde senso. **La sola rimozione del `.detach()` (STEP 2.2) e l'aggiunta di `set_hidden()` (STEP 2.3), come proposto in una versione precedente di questo piano, NON bastano**: il forward continuerebbe a fallire per B>1 con lo stesso errore.

**Da fare (modifica minima)**:
```python
self.previous_output = torch.zeros(1, output_size_DNN)   # invariato in __init__; B dedotto a runtime dal primo forward/da set_hidden

def forward(self, x):
    x = torch.relu(self.fcl(x))                                # [B, output_size_fcl]
    x_combined = torch.cat((x, self.previous_output), dim=1)   # [B, output_size_fcl + output_size_DNN]
    dnn_output = torch.relu(self.dnn_input_layer(x_combined))
    for layer in self.dnn_hidden_layers:
        dnn_output = torch.relu(layer(dnn_output))
    final_output = torch.sigmoid(self.output_layer(dnn_output))
    self.previous_output = final_output                         # nessun detach qui, vedi STEP 2.2
    return final_output
```
Il resto della struttura (FCL → DNN a più hidden layer → output layer con sigmoid) resta identico. Nessun'altra modifica architetturale.

### 2.2 Rimuovere il detach automatico da `forward()` (REQUIRED)

**Oggi** (riga 68):
```python
self.previous_output = final_output.clone().detach().requires_grad_(False)  # disable backpropagation for this variable
```
Questa riga viene eseguita **ad ogni chiamata di `forward`**, cioè ad ogni singolo timestep — quindi il feedback ricorrente della rete (che porta il valore di c del passo precedente) non è mai collegato al grafo dei gradienti, nemmeno per due passi consecutivi, in violazione diretta del punto 5 del metodo ("nessun detach tra timestep dello stesso chunk").

**Da fare**: rimuovere il `.detach()` (già incorporato nella riscrittura di 2.1):
```python
self.previous_output = final_output   # resta nel grafo autograd
```

**Verificato**: [ESEGUITO] test isolato — con questa modifica, il gradiente di un timestep successivo raggiunge correttamente l'input del timestep precedente all'interno dello stesso "chunk" (grafo intatto); applicando invece `.detach()` al confine tra due chiamate (simulando il confine tra chunk), il gradiente viene correttamente bloccato lì e non oltre.

### 2.3 Aggiungere un metodo `set_hidden(h)` batch-native (REQUIRED)

Il controllo di quando "tagliare" il gradiente si sposta dalla rete al training loop (che sa quando inizia un nuovo chunk):
```python
def set_hidden(self, h=None, B=None):
    if h is not None:
        self.previous_output = h
    else:
        self.previous_output = torch.zeros(B, self.previous_output.size(-1))
```
**Perché il default va parametrizzato su B**: `torch.zeros(1, ...)` come default (proposto in una versione precedente di questo piano) ignora il batch size e romperebbe il forward per B>1 esattamente come nel punto 2.1 — `B` va quindi passato esplicitamente dal training loop (o dedotto dalla shape del chunk in ingresso) ad ogni reset. Chiamato con `h=None` a inizio di ogni nuovo mini-batch (reset degli stati, punto 6 del metodo), con `h=previous_output.detach()` all'inizio di ogni chunk successivo al primo dello stesso mini-batch (punto 4 del metodo).

**Non aggiunto (fuori scope)**: nessuna gestione esplicita di device/dtype — l'esperimento reale gira su CPU (`args.use_cuda=False`, cella 5 del notebook) e nessun'altra parte di `RT_KalmanNet_nn.py`/`robust_kalman.py` gestisce device esplicitamente. **OUT OF SCOPE.**

**Corrispondenza matematica**: implementa, per la parte di stato interno della rete, la stessa regola "detached tra chunk, intatto dentro il chunk" già descritta per lo stato del filtro (Step 1.8) — la rete è parte di `Θ` nel senso che i suoi pesi vengono aggiornati, ma `previous_output` è uno **stato ricorrente**, non un parametro, e va trattato come `x̂` e `V`: propagato ma con gradiente troncato ai confini di chunk.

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
        RT_KalmanNet.nn.set_hidden(h_init, B=M)
        Xhat, c_arr, V_final, x_final, V_last, _ = RT_KalmanNet.fnREKF(
            train=True, x_init=x_init, V_init=V_init, T_len=K1, y_override=y_chunk
        )
        loss = criterion(Xhat[:, :, :K1], target_chunk)  # nn.MSELoss(reduction='mean'), invariata rispetto al notebook originale (vedi Nota aperta A)
        loss.backward()          # NIENTE retain_graph=True: ogni chunk è un grafo indipendente
        optimizer.step()

        # stato per il chunk successivo, DETACHED (Execution Summary, punto 3)
        x_init = x_final.detach()
        V_init = V_last.detach()
        h_init = RT_KalmanNet.nn.previous_output.detach()
```
Da rimuovere: `retain_graph=True` (non più necessario, un grafo per chunk) e `torch.autograd.set_detect_anomaly(True)` (era solo debug, non richiesto dalla specifica, da non usare nel training finale).

**Corrispondenza matematica**: questo loop implementa punto per punto l'Execution Summary del PDF — `loss` corrisponde esattamente a `L_{k,c}(Θ)` (la media di `nn.MSELoss` su tutti gli elementi `[M,n,K1]`), un `backward()+step()` per ogni `c`, stato `detached` passato al chunk successivo, reset ad ogni nuovo `k`.

### 3.4 Adattare le celle di plotting di `c_t` (celle 27-28)

`c_array` passa da lista di scalari a lista di tensori `[B]` per timestep → si sceglie l'indice di una traiettoria del batch (es. `c_array[t][0]`) per il plot, stessa logica di prima con un'indicizzazione in più.

---

## STEP 4 — Verifica end-to-end (da fare prima di considerare il task concluso)

Test già previsti:

1. **Test di regressione con B=1**: eseguire `fnREKF` vettorizzata su una singola traiettoria (`B=1`, `T_len=T`, nessun chunking) e confrontare l'output (`Xrekf`, `V`, `θ`) con quello prodotto dalla versione originale non vettorizzata sulla stessa traiettoria/stessi dati — devono coincidere numericamente (entro tolleranza numerica standard, es. `1e-5`). Questo isola eventuali errori di vettorizzazione da eventuali effetti del chunking.
2. **Verifica della bisezione a iterazioni fisse**: su un paio di matrici `P` di test, confrontare il `θ` ottenuto con 50 iterazioni fisse (+ correzione inline di STEP 1.3) rispetto al `θ` ottenuto dal `while` originale a convergenza — deve coincidere entro `1e-5`.
3. **Verifica shape dei Jacobiani batched**: confermare che l'output di `fnComputeJacobianF/H` abbia shape `[B,n,n]`/`[B,p,n]` e che, per un batch di traiettorie diverse tra loro, il risultato per l'elemento `b` dipenda solo dalla traiettoria `b` (nessun termine incrociato).
4. **Il benchmark REKF puro (cella 18, `use_nn=False`) deve restare eseguibile invariato**, passando `B=1` o `B=N_T` (nessuna chunking, nessun training coinvolto) — verifica che i parametri opzionali aggiunti a `fnREKF` non rompano l'uso esistente.
5. **Training end-to-end breve**: lanciare il nuovo loop mini-batch × chunk per poche iterazioni e verificare che la loss diminuisca in modo sensato (nessun `NaN`, nessuna esplosione del gradiente).

Test aggiunti in questa revisione (necessari a verificare che il Task 1 sia *realmente* eseguibile e addestrabile, non solo che non lanci eccezioni):

6. **Gradient flow sui parametri NN**: dopo un forward + backward su un chunk reale, verificare che almeno `output_layer.weight.grad`/`output_layer.bias.grad` non siano `None` e abbiano norma non nulla — idealmente verificarlo per tutti i parametri di `RT_KalmanNet.nn`. Senza questo test, un errore come quello di STEP 1.3 (bisezione non differenziabile) passerebbe inosservato: il training gira senza eccezioni ma non allena la rete.
7. **BPTT intra-chunk senza errori in-place**: verificare che il `backward()` su un chunk di almeno 3 timestep completi senza `RuntimeError` di modifica in-place — cattura eventuali regressioni sul fix di STEP 1.7 (buffer `A`/`C`/`V`).
8. **Detach corretto tra chunk**: verificare che il chunk successivo riceva `x_init.detach()`, `V_init.detach()`, `previous_output.detach()` e che il grafo autograd del chunk precedente non venga mantenuto (un input del chunk `k` non deve influenzare `.grad` di un input del chunk `k+1`).
9. **Batch independence**: eseguire `fnREKF` su un batch di B traiettorie, perturbare *una sola* traiettoria dell'input e verificare che l'output delle altre B-1 traiettorie sia identico — cattura sia un eventuale errore di concatenazione lungo la dimensione sbagliata (STEP 1.4) sia un eventuale broadcasting silenzioso di `c` (STEP 1.4).

---

## Note aperte (non modificate in questa revisione — da confermare col professore)

Questi due punti sono scelte matematiche/di criterio già presenti nel codice **prima** di Task 1. Non bloccano l'esecuzione del BPTT richiesto, quindi non vengono cambiati in questo piano — restano segnalati come domande aperte:

**A. Fattore `n` nella loss.** `nn.MSELoss(reduction='mean')` su un tensore `[M,n,K1]` calcola `1/(M·n·K1)·Σ‖·‖²`, mentre la formula letterale del PDF è `1/(M·K1)·Σ‖·‖²` — un fattore `n` di differenza (verificato numericamente). La stessa `nn.MSELoss(reduction='mean')` su `Xrekf` era già usata nel notebook prima di Task 1. *Nota aperta: la normalizzazione della loss differisce di un fattore n dalla formula letterale del PDF; mantenere il comportamento originale salvo indicazione esplicita del professore.*

**B. `Xn` vs `Xrekf` nella loss.** Ricostruendo la semantica temporale: `Xn[:,i]` è la stima filtrata `x̂_{i|i}` (a posteriori, dopo la misura `y_i`), mentre `Xrekf[:,i]` è la stima a priori `x̂_{i|i-1}` (predizione, prima della misura). Il notebook originale (celle 18 e 24, invariate da Task 1) usa già `Xrekf` come target della loss. *Nota aperta: il PDF usa la notazione x_hat_{t|t}, mentre il notebook storico usa Xrekf nella loss; mantenere il comportamento preesistente salvo conferma esplicita del professore.*

---

## Cosa NON viene toccato

`Simulations/utils.py`, `Extended_sysmdl.py`, `Synthetic_NL_model/parameters.py`, `config.py` (salvo il riuso di `args.n_batch` già esistente, STEP 3.1), architettura/numero di layer della rete (`RT_KalmanNet_nn`), il ramo REKF "puro" del notebook (cella 18) — resta eseguibile com'è grazie alla retro-compatibilità dei nuovi parametri opzionali di `fnREKF`.

Esplicitamente **OUT OF SCOPE**, non toccare in questa implementazione:
- `create_graph=True` sui Jacobiani (`fnComputeJacobianF`/`H`) — approssimazione preesistente, si mantiene `create_graph=False`;
- il bug preesistente di `input_size_fcl` per `input_feat_mode==2` — modalità non usata nell'esperimento;
- generalizzazione device/dtype in `RT_KalmanNet_nn`/`RobustKalman` — esperimento CPU-only per costruzione;
- supporto GPU aggiuntivo;
- il ramo `hard_coded` dei Jacobiani, oltre al batching minimo già descritto in STEP 1.6 (indicizzazione `x_n_temp[:,0]`/`[:,1]`) — nessun'altra modifica;
- refactoring generale della codebase;
- `KalmanNet_nn` "standard" (`KNet/KalmanNet_nn.py`) e la relativa pipeline — non riguardano Task 1;
- architettura della rete (numero/tipo di layer di `RT_KalmanNet_nn`);
- `Simulations/utils.py`, `Extended_sysmdl.py` — non richiedono modifiche per Task 1.

## Nota

Questa è una guida di pianificazione, aggiornata dopo verifica tecnica (test eseguiti realmente sul codice attuale, non solo per ispezione) e pronta per essere discussa con i colleghi. Contiene solo le modifiche verificate come necessarie per eseguire il metodo mini-batch × chunk confermato dal professore e per far arrivare un segnale di training reale ai parametri della NN — nessuna correzione o generalizzazione ulteriore. Nessuna riga di codice del progetto viene scritta finché non la confermi.
