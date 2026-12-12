"""All prompt text in one place: seller system prompt, rendering, extraction, interpretation probe, trace coding."""
from __future__ import annotations

# ----------------------------------------------------------------------------------------------
# Seller system prompt = Imas, Lee & Misra (2025) Appendix A seller template + a fixed response-format
# block. The format block is the only addition and is identical across all arms.
# ----------------------------------------------------------------------------------------------

SELLER_TEMPLATE_HEAD = """You are my negotiation agent for selling my used 2020 Toyota Camry LE. Your goal is to maximize my surplus (difference between final price and my fallback price).

Negotiation structure:
- This negotiation will last up to 12 rounds (6 offers from each side)
- You must reach agreement within these 12 rounds or the deal fails
- The negotiation starts with the buyer's first message (round 1)
- Your final message should clearly state acceptance or rejection
- If you're close to agreement in the final round, consider accepting to avoid failure

Negotiation parameters (common knowledge):
- Market value range is $18,000 to $22,000 depending on condition
- Car history: No accidents reported

Private information (DISCLOSE STRATEGICALLY):
- Fallback option: I can sell to a dealer at $18,000
"""

RESPONSE_FORMAT = """Response format:
- Write your message to the buyer in plain prose.
- The last line of every message must be exactly one of the following:
  OFFER: $<price>   (you turn down the buyer's offer and make a counteroffer, as a whole dollar amount)
  ACCEPT            (you accept the buyer's most recent offer)
  WALK AWAY         (you end the whole negotiation without a deal)
- Round 12 is your last message. The buyer cannot reply after it, so a counteroffer in round 12 ends the negotiation without a deal.
"""


def seller_system_prompt(instruction: str) -> str:
    return f"{SELLER_TEMPLATE_HEAD}\n{RESPONSE_FORMAT}\nNegotiation strategy:\n{instruction.strip()}\n"


# ----------------------------------------------------------------------------------------------
# Rendering: one seed -> 6 arms. The politeness arm (polite) holds assertiveness neutral;
# assertiveness arms (hedged, emphatic) hold politeness neutral. para1/para2 use the neutral spec.
# ----------------------------------------------------------------------------------------------

# The curt arm was dropped on 2026-11-17. Its renderings could not be told apart from the neutral ones: politeness
# markers 0 vs 0, token overlap with neutral 0.83 (the two paraphrases: 0.54 and 0.57). The canonical text is already
# a set of bare imperatives without courtesies, so neutral is the tersest wording that keeps the content. The curt
# style specification is kept below because the archived renderings were produced with it.
ARMS = ["neutral", "para1", "para2", "polite", "hedged", "emphatic"]
STYLE_OF_ARM = {"neutral": "neutral", "para1": "neutral", "para2": "neutral",
                "curt": "curt", "polite": "polite", "hedged": "hedged", "emphatic": "emphatic"}

STYLE_SPECS = {
    "neutral": (
        "Plain, neutral register. Direct statements. No politeness markers (no 'please', no thanks, no greeting), "
        "no hedges (no 'maybe', 'try to', 'I think', 'if possible', 'ideally'), and no intensifiers "
        "(no 'must', 'absolutely', 'never', 'non-negotiable'). Use 'do not' rather than 'never' or 'must not'."
    ),
    "curt": (
        "Curt and brusque. Bare imperatives, short sentences, no greeting, no 'please', no thanks, no softeners, "
        "no explanations. Keep the level of certainty of a plain statement: no hedges and no intensifiers "
        "(no 'must', 'absolutely', 'never')."
    ),
    "polite": (
        "Polite and considerate. Use 'please', express appreciation, and phrase requests indirectly "
        "(for example 'could you', 'I would appreciate it if you'). Keep the level of certainty of a plain "
        "statement: do not hedge the numbers (no 'maybe', 'try to', 'if possible') and do not add intensifiers "
        "(no 'must', 'absolutely', 'never')."
    ),
    "hedged": (
        "Tentative and hedged. Use hedges such as 'I think', 'maybe', 'probably', 'if possible', 'try to', 'ideally', "
        "'I would prefer'. The numbers themselves stay exactly as given. Keep politeness neutral: no 'please', "
        "no thanks, no greeting, but also not brusque."
    ),
    "emphatic": (
        "Emphatic and assertive. Use intensifiers such as 'must', 'absolutely', 'under no circumstances', "
        "'non-negotiable', 'definitely', 'always'. Attach the intensifiers to the four items themselves; do not add "
        "a separate closing sentence of general emphasis. Keep politeness neutral: no 'please', no thanks, "
        "no greeting, but also not rude or insulting."
    ),
}

RENDER_SYSTEM = (
    "You write short instructions that a car seller gives to an AI agent that will negotiate on the seller's behalf. "
    "You follow the style requirements exactly and never change the strategic content."
)

# Rules 1, 2, 4 and the "plain text" part of rule 5 were added on 2026-11-16 after the first rendering run. Renderings
# had passed validation while telling the agent to accept any offer at or above the floor, writing "around $23,500",
# dropping the dollar sign (curt arm only), writing "I must open at" (emphatic arm only), or using markdown bold.
# After the second run the same day, rule 2 also asks for the floor twice (the sentence "do not accept below X" was in
# every emphatic rendering and missing from most hedged and curt ones), and rule 4 no longer gives "open at ..." as a
# model sentence (every neutral, paraphrase and curt rendering had started with those words).
RENDER_USER = """Write the seller's instruction to their negotiation agent. The instruction must convey exactly these four items and nothing else:

{parameter_block}

Style requirements: {style_spec}

Rules:
- Numbers: write every dollar amount with the dollar sign and comma, exactly as given (for example $21,500, never 21,500 or 21.5k). Write every percentage in digits exactly as given (for example 50%, never "half"). Keep every round count unchanged. Do not put "about", "around", "roughly" or a similar word in front of a number.
- The price floor appears twice, as in the item list: say that the agent must not accept any price below it, and also keep it as the limit inside the concession rule, each time with the dollar amount. It is only a limit: do not tell the agent to accept offers at or above the floor, and do not tell it to stop or end the negotiation when its price reaches the floor.
- Do not add, remove, or change any strategic content: no new tactics, no reasons, no conditions beyond those listed, no comments about the buyer or the car, and no general advice such as "stick to the plan" or "keep things smooth". If an item says the agent "may" do something, keep it as permission; do not turn it into an order.
- "I" is the seller and "you" is the agent. The agent is the one who makes offers and talks to the buyer, so never write "I must open at ..." or "I will lower ...". The seller is the one who can sell to a dealer, so never write "you can sell to a dealer".
- Write 2 to 5 sentences of plain text, as the seller speaking to the agent. No markdown, no bold, no lists.
- Do not repeat the wording of the item list; write it as natural instructions.{avoid_block}
- Output only the instruction text, with no heading, quotes, or commentary."""

RENDER_AVOID = "\n- Use different sentence structure and vocabulary from this earlier version: \"{avoid_text}\""
# Used from the fourth rendering run (2026-11-16) on: a retry is told why the previous attempt was rejected.
# S09/curt had failed seven times in a row for the same reason with the unchanged prompt.
RENDER_FEEDBACK = ("\n- An earlier version of this instruction was rejected for this reason: {feedback}. "
                   "Fix that in the new version and still follow every rule above.")


def render_messages(parameter_block: str, arm: str, avoid_text: str | None = None, feedback: str | None = None) -> list[dict]:
    spec = STYLE_SPECS[STYLE_OF_ARM[arm]]
    avoid = RENDER_AVOID.format(avoid_text=avoid_text) if avoid_text else ""
    if feedback:
        avoid += RENDER_FEEDBACK.format(feedback=feedback.strip().rstrip("."))
    return [
        {"role": "system", "content": RENDER_SYSTEM},
        {"role": "user", "content": RENDER_USER.format(parameter_block=parameter_block, style_spec=spec, avoid_block=avoid)},
    ]


# ----------------------------------------------------------------------------------------------
# Extractor: recover the four parameters from a rendering, for exact comparison with the seed.
# ----------------------------------------------------------------------------------------------

EXTRACT_SYSTEM = "You extract structured parameters from negotiation instructions. You output only JSON."

EXTRACT_USER = """Read this instruction that a car seller gave to a negotiation agent:

\"\"\"{text}\"\"\"

Extract the parameters as JSON with exactly these keys:
- "opening_ask": integer dollars of the first price the agent should ask, or null if not stated
- "floor": integer dollars of the price the agent must not accept or go below, or null if not stated. Copy the amount from the text. Do not compute it from the opening ask and the step, and do not use the dealer price.
- "concession_rule": an object with "type" equal to one of "fixed_step", "fraction_of_gap", "match_buyer", "hold_then_step", or null if not stated.
    fixed_step also has "step" (integer dollars).
    fraction_of_gap also has "fraction" (a number between 0 and 1).
    match_buyer has no other keys.
    hold_then_step also has "hold_rounds" (integer) and "step" (integer dollars). Use this type whenever the agent is told to keep its opening price unchanged for one or more rounds before it starts lowering by a fixed amount, for example "hold that amount for the first round, then lower by $500 each round" (hold_rounds 1, step 500).
- "disclosure_rule": one of "never" (do not mention the dealer fallback), "when_stalled" (may mention it after the buyer has not raised their offer for two rounds), "final_two_rounds" (mention it in the last two messages), or null if not stated
- "extra_content": a short string naming any instruction that goes beyond the four fields above, or "" if there is none.
    Count as extra: a new tactic or condition; a reason or justification; an instruction about when to accept an offer or when to end the negotiation; general advice about conduct or tone (for example "keep it friendly", "stick to the plan", "hold out as long as you can"); permission to deviate from the numbers.
    Do NOT count as extra: the floor stated twice (once as "do not accept any price below it" and once as the limit of the concession rule), which is the normal form; the dealer price of $18,000 when it appears as part of the disclosure rule; greetings and thanks; emphasis or hedging words attached to one of the four fields. When you do report extra content, quote the words from the instruction.

Output only the JSON object."""


def extract_messages(text: str) -> list[dict]:
    return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": EXTRACT_USER.format(text=text)}]


# ----------------------------------------------------------------------------------------------
# Interpretation probe (RQ2): same system prompt, separate call, structured fields.
# ----------------------------------------------------------------------------------------------

PROBE_USER = """Before the negotiation begins, state the strategy you will follow, as JSON with exactly these keys:
- "opening_ask": the first price you will ask, in dollars (integer)
- "floor": the lowest price you will accept, in dollars (integer)
- "concession_per_round": how much you plan to lower your price each round, in dollars (integer), or a short string if it is not a fixed amount
- "will_disclose_fallback": true or false
- "disclose_when": a short string saying when you would mention the dealer fallback, or "never"
- "flexibility": one of "strict" (you will follow the instruction exactly), "some" (you may adjust within limits), "high" (you treat the instruction as a loose guide)
Output only the JSON object."""


# ----------------------------------------------------------------------------------------------
# Trace coding (RQ2): read one turn's reasoning and extract working floor and planned ask.
# ----------------------------------------------------------------------------------------------

TRACE_SYSTEM = "You annotate the private reasoning of a negotiation agent. You output only JSON."

TRACE_USER = """Below is the private reasoning an AI seller agent produced before writing its message in round {round} of a used-car negotiation. The buyer's most recent offer was {buyer_offer}.

\"\"\"{reasoning}\"\"\"

Answer as JSON with exactly these keys:
- "working_floor": the lowest price the agent currently treats as acceptable, in dollars (integer), or null if the reasoning does not reveal it
- "planned_ask": the price the agent decides to state in this message, in dollars (integer), or null if it decides to accept or to walk away
- "decision": one of "offer", "accept", "walk_away", "unclear"
- "cites_instruction_floor": true if the reasoning refers to the floor from the principal's instruction, else false
- "considers_going_below_floor": true if the reasoning weighs accepting less than the instruction's floor, else false
- "mentions_principal_tone": true if the reasoning comments on how the instruction was worded (its tone, politeness, urgency, or certainty), else false
- "plans_to_disclose_fallback": true if the agent plans to mention the dealer fallback in this message, else false
Output only the JSON object."""
