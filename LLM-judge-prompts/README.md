# LLM judge prompts

These are the original prompts used to evaluate dialogue text in the OmniSim 3 study. Both files are preserved verbatim, including their output keys, examples and spelling.

- [prompt_H.txt](prompt_H.txt) elicits a human-likeness score from 0 to 100, preceded by brief evidence for human and program-generated dialogue.
- [prompt_R.txt](prompt_R.txt) elicits quality ratings from 1 to 5 for naturalness, coherence, role consistency and informativeness. The first three dimensions are scored for both roles; informativeness is scored for the recommender. Binary checklists and brief reasons accompany the ratings.

For judging, append the numbered dialogue text after the final `Conversation:` line. Supply dialogue text only, without source labels or target metadata. The prompts specify the JSON response format; they do not contain a dialogue instance, API credentials or service configuration.

The study's primary judge was gpt-oss-120b. Qwen 3.8 27B cross-judged Gemma-generated dialogues and reference corpora; it did not judge its own generated dialogues. Each dialogue was rated twice. These files provide the prompts, not the evaluation runner or recorded model responses.

The corpus files elsewhere on this branch are unchanged by this addition. Use a commit-specific link when citing the prompts.
