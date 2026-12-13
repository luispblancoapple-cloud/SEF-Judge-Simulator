# How to Ask an LLM for More Judge Questions

You have two effortless ways to expand the question bank for **Standard**, **Hard**, or **Adversarial** difficulty:

---

## Method 1: Directly in the Web App (No Setup Needed — Works on GitHub Pages)
1. Open the simulator (locally or on GitHub Pages) and expand **"Ask an LLM to Create More Questions for Any Difficulty"** at the bottom.
2. Pick your **Target Difficulty** (`standard`, `hard`, or `adversarial`), **Question Count**, **Persona**, **Team Role**, and an optional **Focus Topic**.
3. Click **Copy Grounded LLM Prompt**.
   * The prompt automatically includes our verified Step 4–9 numbers, caveats, JSON schema, and existing question topics so the LLM won't hallucinate metrics or repeat old prompts.
4. Paste the prompt into **Antigravity**, **ChatGPT**, **Claude**, or **Gemini**.
5. Paste the returned `[ ... ]` JSON array into **Step 2: Paste JSON Array** and click **Validate & Add to Active Bank**.
   * New questions save immediately into your browser's `localStorage` so you can practice them right away, or click **Export Custom JSON** to share a `.json` pack with teammates.

---

## Method 2: Permanently Commit New Questions for All Teammates
Once you have a `.json` file of approved questions from Method 1 (or ask Antigravity directly: *"Generate 6 more adversarial questions into `judge_simulator/questions_bank.js`"*):

1. Dry-run validate the JSON batch against the rubric engine:
   ```bash
   python judge_simulator/merge_questions.py custom_judge_questions.json --dry-run
   ```
2. Merge permanently into `judge_simulator/questions_bank.js`:
   ```bash
   python judge_simulator/merge_questions.py custom_judge_questions.json
   ```
3. Commit and push to `main`:
   ```bash
   git add judge_simulator/questions_bank.js
   git commit -m "Add new judge practice questions"
   git push
   ```
   GitHub Actions will automatically redeploy GitHub Pages so all teammates see the new questions within ~1 minute.
