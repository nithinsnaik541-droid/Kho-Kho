# Easy Guide: How Our Kho-Kho Genetic Algorithm Works

If you only need to explain the core idea in **1–2 minutes**, read this! You can also run **`simple_khokho_ga.py`**—it puts the whole project into one short, easy-to-read file.

---

## 1. The Idea in One Sentence
We have **3 defenders** standing on a **27 m × 16 m** Kho-Kho court, and we use a **Genetic Algorithm (GA)** to automatically find the best positions for **9 chasers** so defenders have almost nowhere to escape.

---

## 2. How the Genetic Algorithm Works (4 Simple Steps)
Think of each chaser layout (9 `(x, y)` points) as one **candidate team formation**:

1. **Initialize (Generation 0):** Create 40 random chaser formations inside the court.
2. **Score Each Formation (Fitness):** Give every formation a score out of 100:
   - **Smaller defender escape space** → higher score
   - **Shorter distance from chasers to defenders** → higher score
   - **Players standing too close (`< 1.8 m`)** → penalty subtracted (so players don't stack on one spot!)
3. **Select & Combine (Selection + Crossover):** Keep the best 2 formations (**Elitism**), pick strong parent formations (**Tournament Selection**), and swap half of their player positions to make new child formations (**Crossover**).
4. **Slightly Adjust (Mutation):** Randomly nudge a few player coordinates by a small amount and repeat for 80 generations. Over time, the score rises and locks onto a smart formation.

---

## 3. Which File Should I Show?
- **To explain the code easily to an invigilator:** Open **`simple_khokho_ga.py`** (everything in one clean ~170-line script) and run:
  ```powershell
  .\.venv\Scripts\python.exe simple_khokho_ga.py
  ```
- **To show the full dark sports dashboard:** Run **`app.py`** / **`main.py`**:
  ```powershell
  .\.venv\Scripts\python.exe main.py
  ```
- **To show the live web version:** Run **`vercel_app\dev_server.py`** or open your deployed Vercel link.
