# Correcting plans with the AI assistant

The **AI assistant** lets you inspect and fix your 2D DXF plan and 3D IFC model by clicking elements or places and writing plain instructions—for example, resizing a door, renaming a room, moving a tree, or adding missing furniture. You can send requests one by one or collect several requests in a queue and run them together.

For the **automatic AI review** that runs during DXF/IFC creation and for global provider/API setup, see [AI assistant and automatic AI review](ai_review.md).

## 1. Opening the assistant

1. Finish processing your project and generate the clean model (**DXF/IFC** -> **Compute everything**).
   - For indoor projects, the assistant works on the **Orthophoto (clean)** plan variant. If **Point cloud (fast)** is active, the assistant shows a banner with **Switch to ortho**.
   - For outdoor drone projects, the assistant works once the outdoor environment scene exists (`samcloud/drone/run_environment.py`).
   - Projects classified with FlurSeg deliver point clouds only and have no **DXF/IFC** page.
2. Open **DXF/IFC** -> **DXF** or **IFC** in the sidebar. The **AI assistant** card appears below the 2D plan or 3D model whenever an AI provider is enabled and configured.
3. Click **AI model** in the card header (optional) to adjust the per-project provider, model, thinking **Effort**, **Allow photos in the chat**, **Apply changes** mode (**Yes**, **No**, or **Auto**), and **What matters most in this project?** / project tips.
4. Click **Adjust** if you want a guided four-step layout (**1. Goal**, **2. Describe**, **3. Picture (optional)**, **4. Send**), or use the controls directly below the chat.

## 2. Marking an element, a place, or attaching photos

Before writing an instruction, tell the assistant what you mean:

- **Select existing elements:** click an element in the 2D plan or 3D IFC view. Hold `Ctrl` and click to add or remove elements (up to 20 items at once). Clicking empty space picks a coordinate point (`Point x ... / y ...` indoors, or `Point E ... / N ...` in LV95 outdoors).
- **Mark something missing:** toggle **Mark something missing** (or select it in **Adjust** step 1). Optionally choose **What is missing?** (**Door**, **Window**, **Wall**, **Furniture**, **Ceiling object**, **Room**, **Roof part**, **Other**) and enter details in **More exactly (e.g. wardrobe)**. Then click the empty spot (or drag a rectangle in the 2D indoor plan) to place a magenta marker. You can also mark a missing spot from the **Dense cloud** viewer using **Something is missing here**, then continue in **DXF/IFC**.
- **Attach photos (optional):** click **Attach photo** (or drag and drop / paste with `Ctrl+V`) to add up to 4 JPG, PNG, or WebP images (HEIC is not supported). Or click **Project photo of this place** to pick from existing project photos that see your selected location.

## 3. Writing a good request

Write short, concrete instructions in plain words. Give dimensions in metres or centimetres, name the exact target type or room name, and select only the relevant element or place. When collecting requests in the queue, put **one location** and **one task** per request.

Five short examples:

1. **Resize an opening:** select a door -> `"Make this door 90 cm wide."`
2. **Add missing furniture:** mark an empty spot -> `"Add a wardrobe here, 2.0 m wide and 0.60 m deep, reaching up to 2.20 m."`
3. **Rename a room in both languages:** select a room -> `"Rename this room to Schlafen / Bedroom."`
4. **Fix a wall and join neighbours:** select a wall stub -> `"Shorten this wall back to the door so it does not block the passage."`
5. **Outdoor correction:** select a tree or fence -> `"Set this tree's height to 7.5 m."` or `"Delete this duplicate fence."`

## 4. Collecting requests in the queue and sending them together

Instead of waiting after each single edit, you can collect a whole list of changes and let the assistant process them in one run:

1. Select **exactly one** location (one element, one clicked point, or one missing-place marking) and type your instruction.
2. Click **Add to queue**. The request is added to **Collected requests (N)** and the selection/text field clears immediately for your next item. (Photos attached directly with **Attach photo** belong to direct **Send** messages only and are not added to the queue.)
3. Manage the list in **Collected requests (N)**:
   - Click the numbered location button (**Go to the location**) to jump to that spot in the 2D plan and 3D viewer. Numbered badges appear on the plan.
   - Use the **up** / **down** arrows to change the order (later requests can build on earlier ones).
   - Click **Edit** to change the instruction, or click a new place in the view and click **Save with new location**.
   - Use the checkbox (**Send request**) to include or skip individual drafts, or click **Delete** to remove a draft.
4. Click **Send N requests**. SAMcloud automatically packs the ticked requests into as few packets as fit the model's context window, tool-call budget, and per-request cost limit (the label beside the button shows `Goes to the AI in N packets`). If a packet still overflows at runtime, SAMcloud splits it in half and retries.

Click **Cancel** while sending to stop after the current packet finishes; any unsent requests stay in the queue as drafts.

## 5. Progress display

While a single question or queued batch is running, the panel shows:

- a live progress line with elapsed time, the current step in plain words (**waiting for reply**, **reads the plan**, **looks at photos**, **looks at the point cloud or splat**, **prepares a change**, **checks the change**), and the step count;
- a **last sign of life ... ago** notice if no tool or model activity has arrived for more than 60 seconds;
- for the queue: a progress bar (`N of M requests handled`, plus `Packet X of Y`), and a live status badge per item (**Waiting**, **In progress**, **Handled, checking**, followed by **Proposed**, **Applied**, **Question**, **Not done**, **Answered**, **Failed**, **Location no longer found**, or **No longer applies**).

## 6. What the assistant looks at and how it checks its own result

Every request follows SAMcloud's fixed working order (`WORKING_ORDER` in `samcloud/assistant/prompts.py`):

1. **Trusts your observation unless contradicted:** the assistant takes what you wrote as true unless both measurements and photos clearly contradict it (in that case it asks back).
2. **Checks all evidence first:** before editing, it reads element details (`element_details`), looks at project photos of the spot (`element_photos`, `photos_at`), inspects a current Gaussian splat (`splat_view`, if available and the GPU is free), and checks surrounding elements and the point cloud (`points_in_box`, `section`, `fit_surface`, `wall_continuation`, `wall_behind`). The point cloud alone can have filled or snapped gaps, so photos and neighbours are checked too.
3. **Keeps neighbours consistent:** openings, collinear walls, and joining walls move along so walls in one line stay straight. Room outlines follow edited walls automatically when changes are accepted.
4. **Checks its own result:** after editing, the assistant inspects changed and neighbouring elements (`element_details`, photo, or section). In addition, SAMcloud runs deterministic plan checks (wall overlaps, wall gaps > 0.05 m, detached rooms or room gaps, openings outside their host wall) and full domain QA before accepting a proposal. If a check finds a problem, the assistant gets up to three repair attempts to fix it before the request is finalised.

## 7. Reading proposals, partial proposals, accept, the eye, and undo

### Proposals and **Apply changes** mode

Depending on **Apply changes** in **AI model** (or the provider default for **Full control** in **Settings**):

- **No** (default for local Ollama): changes stay as a **Proposal** for you to review first.
- **Yes** (**Full control**, default for cloud providers): changes that pass the checks are applied immediately. With a direct **Send** this includes deletions and large edits, without asking; in the queue, deletions and edits of more than 5 elements wait for confirmation. **Undo** reverts them.
- **Auto**: changes are applied immediately only when measurably better on photo/point-cloud realism and hygiene without regression, or for clean rename/type/delete wishes; otherwise they stay as a proposal with the measured numbers shown.

In the 2D plan and 3D IFC viewer, proposed changes are colour-coded: **green** = added, **red** = removed, **amber** = moved or modified. The summary lists each changed element with before -> after values and the assistant's note explaining what it checked.

### Partial proposals

In the request queue, if a request made multiple edits and trailing operations failed QA while earlier operations passed, SAMcloud salvages the valid part as a partial proposal and notes **Part of the change was left out** with the reason. A partial proposal is never applied automatically, not even with **Yes** or **Auto**; it waits for you to accept or reject it.

### **Accept**, **Accept all**, **The eye**, and **Undo**

- **Accept** / **Discard** (or **Accept** / **Reject** in the queue): saves the proposal into the edit history and automatically re-exports DXF and IFC. Proposals that delete elements or touch more than 5 elements ask for confirmation once.
- **Accept all (N)**: in the queue, accepts all open proposals in order (confirming any deletions or large edits together once). If a proposal builds on an earlier one that you rejected or that failed, it is marked and skipped.
- **The eye** (**Shown** / **Hidden** button on proposed or applied queue items): temporarily hides a change (and any later changes that build on it) in the 2D and 3D views so you can compare before and after without modifying any files on disk. In outdoor DXF previews, hidden applied changes appear as a light outline; in the 3D IFC viewer, they appear as a light volume.
- **Undo**: available in the **Changes** list on the right (and on the **Applied** banner in full control). Undoing an edit that deleted elements or touched more than 5 elements asks for confirmation, then rebuilds the remaining active edits and re-exports DXF and IFC.
- **Better** / **Not better**: for accepted chat edits, you can mark whether the result helped; **Not better** undoes the edit and teaches the assistant not to repeat that pattern (see [ai_review.md](ai_review.md)).
- **Place it anyway**: if the point cloud shows nothing at a marked spot, the assistant asks before placing an object manually; click **Yes, place manually** (or **Place "..." anyway** in the queue).

## 8. What happens on a recalculation

Every accepted edit is stored in `products/assistant/<level>/edits.json` by **element signature** (element type and geometry) alongside the automatic base plan (`plan_model.base.json`).

When you recompute the clean plan, refine openings, or re-run the pipeline, SAMcloud keeps your accepted edits:

1. It saves the newly computed plan as the new base.
2. It matches each stored edit by signature (because element IDs can change on recalculation) and re-applies active and previously stale edits in order.
3. Room outlines are automatically closed around removed walls or openings.
4. If an edit (or part of a larger edit) can no longer match an element or violates geometry rules on the new plan, it is marked **no longer applies** (`stale`) with the exact reason—it is never silently dropped. You can inspect or remove stale entries in **Changes**.

## 9. What to do when a request fails

| Message / badge | Cause | Solution |
|---|---|---|
| **The point cloud shows nothing at this place** | No points support adding the element | Confirm with **Yes, place manually** / **Place "..." anyway** if you know the object is there |
| **Quality check found problems** | Proposed edit creates an overlap, invalid room outline, or opening outside its host | Reword the request more specifically (for example, shorten the wall first) or adjust adjacent elements first |
| **Location no longer found** | Element changed or disappeared after a plan recalculation | Click the new element or place in the view and click **Use the clicked place as location** |
| **Answer cut off** / **Context full** | Model ran out of output tokens or context window | Shorten the instruction, send fewer requests per batch, lower thinking **Effort**, or choose a model with a larger context window |
| **Stopped after N tool calls** | Model reached `max_tool_calls` without finishing a proposal | Select the exact element and specify target dimensions directly |
| **Cost limit reached** | Estimated cost exceeds your request or daily project limit | Increase or zero the USD limit in **Settings -> AI assistant**, or switch to a local model / Claude subscription |
| **Server not reachable** / **Model without tool support** | Local Ollama/OpenAI server is stopped, or chosen model cannot call tools | Start the server and select a tool-capable vision model in **Settings -> AI assistant** |

## 10. Privacy and switching pictures off

- **Project photos, splat views, and section slices:** whenever the assistant views project photos or renders a splat view via its tools, SAMcloud always applies the mandatory **privacy blur** (people, faces, screens, and licence plates are pixelated; if a mask cannot be built, the photo is withheld and never sent unblurred). See [ai_review.md](ai_review.md) for mask settings.
- **Photos you attach yourself:** images added via **Attach photo** (or drag/paste) have location and EXIF metadata stripped, **but people inside them are not pixelated**. Use a local model (Ollama) if you must keep attached photos on your own computer.
- **How to switch pictures off:**
  - Per project: click **AI model** in the assistant header and uncheck **Allow photos in the chat**.
  - Globally (chat and automatic review): open **Settings -> AI assistant** and enable **Text only**. (Models without image support automatically run text-only.)

## 11. Provider limits

- **Tool calls per request:** `max_tool_calls` defaults to `20` in `config/ai_assistant.yaml` for a single request. In the queue, the limit scales with the number of requests in a packet up to the hard cap.
- **Timeouts and output tokens:** default chat `request_timeout_s` is `120` s and `max_output_tokens` is `4096` (automatically increased up to the context window limit on a retry if an answer is cut off).
- **Context window:** requests are trimmed to fit 80% of the model's context window (minimum `16,384` tokens for Ollama `auto`, up to `98,304` tokens depending on free VRAM). If a request overflows, SAMcloud retries once in a fresh context without chat history.
- **Cost and subscription limits:** `cost_limit_request_usd` and `cost_limit_project_day_usd` apply to billed API providers (**Claude (Anthropic)**, **OpenAI**, **OpenRouter**, **Other**); **Ollama** and **Claude (subscription)** have no per-token cost limits. Claude subscription runs are still subject to your plan's 5-hour and weekly usage limits (see [ai_review.md](ai_review.md)).
- **Input limits:** at most `20` selected elements/markings, `4000` characters per instruction, and `4` attached photos per message.
