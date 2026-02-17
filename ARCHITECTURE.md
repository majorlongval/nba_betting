# 🏛️ JARVIS NBA WAR ROOM ARCHITECTURE

This is how our specialized agents feed into the **Master Brain V4** (Deep Neural Network) to produce your final betting recommendations.

---

### 📥 THE SPECIALIZED AGENTS (INPUTS)

1.  **🛡️ Rest Specialist:** Tracks back-to-back games, travel schedules, and fatigue levels.
2.  **⚡ Efficiency Engine:** Analyzes points per field goal attempt (FGA) to find teams that "make their shots count."
3.  **🏀 Glass Dominator:** Measures rebounding differential—essential for winning the possession battle.
4.  **🔒 Security Scout:** Monitors turnover variance to detect teams prone to high-risk mistakes.
5.  **🏁 Closer Logic:** Evaluates 4th-quarter performance, Free Throw %, and clutch-time efficiency.
6.  **🏥 Scout / Star Index:** Adjusts projections for star injuries (e.g., -7.5 for KD out) and bench depth.
7.  **😤 Humiliation Agent:** Tracks "embarrassment bounce-backs"—teams coming off 20+ point blowout losses.
8.  **⚖️ Whistle Watcher:** Profiles referee crews for statistical leanings toward underdogs or home teams.
9.  **👤 Shadow Score:** Estimates bench production potential when starters are missing.
10. **📈 Pace Pivot:** Adjusts confidence based on the total game tempo (High Pace = High Variance).

---

### 🧠 THE MASTER BRAIN (PROCESSING)
**Architecture:** Deep Multi-Layer Perceptron (Neural Network) - Version 4 (10-Agent Edition)
**Job:** Instead of just "averaging" the inputs, the Brain looks for **non-linear patterns**. 
*   *Validation:* **65.03% Precision** using Series 6 Deep Brain architecture.
*   *Example:* If **Rest Specialist** says a team is tired, AND **Pace Pivot** says it's a high-tempo game, the Brain knows the "Efficiency" of that team will drop twice as fast in the 4th quarter.

---

### 📤 THE OUTPUT
**Revenue Optimization Layer**
1.  **Confidence Check:** Must be **> 54%** to trigger a bet.
2.  **Dynamic Staking:** Scales risk from **$2.00 to $10.00** based on precise probability.
3.  **Final Verdict:** "PASS" or "XX Units ($X.XX)".
