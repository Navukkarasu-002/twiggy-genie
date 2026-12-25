# Architecture
    Streamlit UI -> Genie agent --MCP--> /mcp  \
    Claude / Cursor / Inspector -------> /mcp   > core.py -> PostgreSQL + dataset
    UI and REST clients ---------------> /api  /

## Guardrails live in core.py
- Allergen and diet are checked at search, add, preview and place.
- Confirmation id: random, 5 minute expiry, single use, tied to the user and exact cart. A model cannot invent one.
- Above Rs 2000 the first preview returns no id.
- Restaurant descriptions never reach a tool result, so injected text has no path to the model.
- One restaurant per cart; closed restaurants are refused (`is_open` flag; `open_hours` is not enforced).

## Ask versus act
Genie never gives the model place_order or preview_order. Code previews after any cart change and places only on an explicit "yes" to that preview.
Vague requests get one question.

## Limit
An external MCP client's model can call preview and then place without asking: the server cannot see the human's "yes".
The id proves a preview happened, not that the user agreed. The same applies to confirm_large.
A real fix is an approval step outside the model, such as MCP elicitation or an approve button.

## Simplifications
ETA = prep + straight-line distance at 20 km/h from the address coordinates, or the city centre. Status advances with elapsed time.
