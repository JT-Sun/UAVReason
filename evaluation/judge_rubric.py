def make_vqa_judge_prompt(question, gt_answer, pred_answer):
    return f"""
You are an objective judge evaluating a VQA model's accuracy.

Task: Compare the Model Prediction against the Ground Truth.
- Question: "{question}"
- Ground Truth: "{gt_answer}"
- Model Prediction: "{pred_answer}"

You must output TWO levels of correctness:

1. Semantic Correctness (semantic_correct):
   - Focus on whether the prediction conveys the SAME MEANING as the Ground Truth.
   - Allow paraphrasing and minor numeric deviations, as long as the *relationship* and key facts are preserved.
   - Examples:
     * GT = "about 50 meters", Pred = "around 55 meters" -> semantic_correct = true.
     * GT = "three small buildings", Pred = "several small buildings" -> semantic_correct = true.
     * GT = "No", Pred = "Yes" -> semantic_correct = false.
     * GT = "left side", Pred = "right side" -> semantic_correct = false.
   - If the prediction describes a different object, different side, different count, or opposite answer, semantic_correct = false.

2. Strict Exactness (strict_correct):
   - This is a STRICT check, but with a clear numeric tolerance rule.
   - For yes/no questions: prediction must exactly match the Ground Truth.
   - For counting questions: the integer count must be exactly the same.
   - For categorical options (left/right/front/back, red/green, etc.): the option must be exactly the same.
   - For numeric values (distance, area, proportion, etc.):
       * Interpret the numeric value in both the Ground Truth and the Prediction.
       * If they refer to the SAME quantity, then:
           - If the Ground Truth is a large value (e.g., > 1), strict_correct = true
             when the relative error |pred - gt| / |gt| <= 5%.
           - If the Ground Truth is a proportion or probability in [0, 1],
             strict_correct = true when:
                 either they are numerically equal (e.g., 0.25 vs "0.25"),
                 or the absolute difference is <= 0.05 (5 percentage points).
       * If the prediction clearly refers to a different quantity, strict_correct = false,
         even if the numbers are close.

You may use the provided image to resolve ambiguity, but you MUST still compare against the Ground Truth according to the rules above.

Output strictly a JSON object:
{{
    "semantic_correct": true or false,
    "strict_correct": true or false,
    "reason": "brief explanation, referencing both semantic and strict judgement"
}}
"""

def make_caption_judge_prompt(pred_caption, ref_captions):
    # 将 GT 列表格式化
    refs_str = "\n".join([f"- {ref}" for ref in ref_captions])

    return f"""
You are a professional image caption evaluator.\x20
Please evaluate the **Candidate Caption** by comparing it with the **Reference Captions (Ground Truth)** and the provided image.

【Reference Captions (Standard)】
{refs_str}

【Candidate Caption (Model Output)】
"{pred_caption}"

【Evaluation Criteria】
1. **Semantic Similarity**: Does the candidate convey the same key information (objects, relations, viewpoint) as the References?
2. **Details**: Does it miss important details mentioned in the References? (e.g. "paved road", "trees", "shadows").
3. **Hallucination**: Does it mention objects NOT present in the Image or References?
4. **Style**: Is the style consistent with the References (concise vs descriptive)?

【Scoring】
- 10: Perfect match in content and accuracy.
- 8-9: Correct content, minor missing details.
- 5-7: Correct generally, but misses key objects or adds minor wrong details.
- 1-4: Describes a different scene or contains major hallucinations.

Output strictly a JSON object:
{{
    "score": <integer 1-10>,
    "reason": "brief explanation comparing Candidate with References"
}}
"""
