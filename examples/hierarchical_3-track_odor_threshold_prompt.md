# IntegraPose-B Parameters to use for this prompt:
- Window Length: 3
- Overlap: 0.5
- Sample FPS: 5
- Reasoning Budget: 1024
- Reasoning Effort: Auto (from budget)
- Context Window (KV): 25600
- Max Output Tokens: 2048
- Image Min Tokens (-1 = Auto): -1
- Image Max Token (0 = native): 0
- Show Target ROI Ring on Full Frame: On
- Show Target ROI Ring on Zoom Crop: On

--------------------------------------------
# Prompt for using in IntegraPose-B:
--------------------------------------------

# Hierarchical 3-Track Home-Cage Behavior Ethogram
# Dorsal (top-down) view. Score `posture` (exclusive), `action` (multi), and `modifier` (multi) INDEPENDENTLY on every frame.
# Stationary does NOT mean motionless. Head, neck, forebody, and limb movements may occur without whole-body translation.
# BL = reference nose-to-tail-base length during neutral, straight, floor-level posture. bodySpan = current projected nose-to-tail-base distance. Exclude the tail.

## Track: posture (exclusive)
- locomotion: coordinated whole-body movement producing displacement across the cage floor; excludes in-place pivots, localized repositioning, and anchored reaches.
- stationary: remains within the same localized floor position without rearing or substantial bedding concealment; permits head, neck, forebody, limb, and in-place rotational movements.
- supported_rearing: forequarters (head, ears, shoulders, and forepaws) visibly leave the textured woodchip bedding and cross ONTO or brace/lean upward against ANY smooth angled cage wall, corner, or rim (including upright wall-checks beside/above the nose port; distinct from horizontal floor-level nose contact inside the port). Because the camera is top-down (dorsal view), a mouse leaning up an angled wall can look elongated — ALWAYS prioritize `supported_rearing` over `stationary` + `stretch_attend` whenever the forequarters/paws are elevated off the bedding onto the smooth wall surface.
- unsupported_rearing: rises vertically onto hind legs in open floor space with forepaws visibly off the bedding and NOT touching any wall (body becomes compact/foreshortened from above with head/snout lifted upward toward the camera; use conservatively — only when upward vertical lift is visually unmistakable, never for horizontal floor-level `orienting` or head turns).
- hiding: most or all of the body is submerged beneath bedding, confirmed by visible concealment or continuous burrowing evidence.
- other: clearly identifiable unlisted posture (e.g., jumping, climbing, experimenter handling).
- uncertain: insufficient visual or temporal evidence to determine posture.

## Track: action (multi)
- sniffing: visible investigative nose movements, including short extensions, bobbing, substrate-directed or air-directed investigation, AND sniffing the wall, air, or area immediately around/beside/above the port opening before entry or after withdrawing the nose from the port (during either `stationary` or `locomotion`). Directional head turning alone is insufficient. Excludes `port_sniffing`.
- port_sniffing: nose tip is visibly INSIDE the designated nose port opening (verify in ZOOM — nose tip / magenta nose ring inside or centered directly in the PORT opening, typically `PORTDist <= 0.15 BL`). STRICT BOUNDARY — the moment the nose tip pulls back out of the opening, hovers beside/above/below the port, or sniffs around the outer rim/wall (`PORTDist >= 0.16 BL` or visible separation in ZOOM), IMMEDIATELY terminate `port_sniffing` and switch to `sniffing` (if still investigating around the port) or `none`. NEVER merge or bridge separate port visits across a withdrawal; count EVERY distinct insertion and re-entry separately, including sustained motionless nose-in-port contact. Proximity or hovering outside the opening is NEVER `port_sniffing`.
- digging: active paw-driven bedding displacement or head/forebody burrowing into substrate. May coexist with `hiding`. Excludes static bedding mounds and ordinary walking.
- grooming: repeated self-directed pawing, licking, or cleaning of face, whiskers, ears, or body. Hunched posture alone is insufficient.
- none: no observable identifiable action.
- other: clearly identifiable unlisted action (e.g., bar-biting, hind-leg scratching).
- uncertain: insufficient visual or temporal evidence to determine action.

## Track: modifier (multi)
- orienting: directional turning or scanning of the head or forebody relative to localized hindquarters. May occur during stationary posture or rearing. Excludes self-directed grooming and routine locomotor movements.
- stretch_attend: anchored hindquarters with horizontal floor/bedding-level torso/neck elongation (`bodySpan > 1.15xBL`; entire body stays low over the bedding). Excludes locomotion, rearing (never label when forequarters cross off the bedding onto the smooth wall surface), hiding, and unanchored stretching.
- immobile: no detectable head, torso, or limb movement across consecutive frames, excluding respiration and minor physiological movements.
- none: no observable identifiable behavioral modifier.
- other: clearly identifiable unlisted behavioral modifier.
- uncertain: insufficient visual or temporal evidence to determine modifier.

# General principles
- Inspect the full frame before localized regions or ZOOM.
- Use surrounding frames to resolve movement, elevation, contact, and behavioral transitions.
- Classify observable behavior, not inferred motivation or physiological activity.
- Do not infer behavior from proximity, body shape, or previous labels alone.
- Treat numerical thresholds as approximate visual guides unless measured; never fabricate measurements.
- Merely walking parallel to or resting beside a wall on the bedding is NOT `supported_rearing`; require visible elevation of head, shoulders, or forepaws off the bedding onto the smooth wall/rim surface.
- Animal absence alone does not establish hiding.

# Hierarchical classification
- Posture — assign exactly one physical posture or movement state.
- Action — assign all compatible observable actions.
- Modifier — assign all compatible observable behavioral modifiers.
- Posture precedence — hiding > rearing > locomotion > stationary.
- Evaluate tracks independently and preserve valid co-occurrences.
- `none` and `uncertain` are standalone labels within their respective tracks.
- `sniffing` and `port_sniffing` are mutually exclusive.
- `stretch_attend` requires `stationary` posture (excludes `supported_rearing` and `unsupported_rearing`).
- `orienting` may coexist with `stretch_attend`, `sniffing`, or rearing.
- `supported_rearing` may coexist with `sniffing`, `orienting`, or `port_sniffing` (if nose enters port while elevated on the wall).
- `immobile` excludes locomotion and active movements, but permits sustained port contact and held postures.
- `hiding` may coexist with `digging` when active bedding displacement is visible.
- Uncertainty in one track does not imply uncertainty in another.

# Stationary behavioral combinations (illustrative examples only — NOT additional labels or defaults)
- Passive stationary -> stationary + [none] + [immobile].
- Stationary orienting -> stationary + [none] + [orienting].
- Stationary stretch-attend -> stationary + [none] + [stretch_attend].
- Stationary investigative scanning -> stationary + [sniffing] + [orienting].
- Stationary investigative stretch-attend -> stationary + [sniffing] + [stretch_attend].
- Stationary port investigation -> stationary + [port_sniffing] + [none].
- Stationary port stretch-attend -> stationary + [port_sniffing] + [stretch_attend].
- Stationary sustained port contact -> stationary + [port_sniffing] + [immobile].
- Assign all supported compatible modifiers simultaneously.

# Handling ambiguity
- `none` — behavior is observably absent.
- `uncertain` — evidence is insufficient to determine behavior.
- `other` — a distinct unlisted behavior is observable.
- Never substitute `none` or `other` for uncertainty.

# Temporal boundaries
- Score each frame in the window using surrounding frames as context.
- Start and terminate labels at observable behavioral transitions.
- Maintain sustained behaviors between characteristic movements when continuity is evident, EXCEPT `port_sniffing` — never bridge `port_sniffing` across even a brief withdrawal where the nose leaves the port opening.
- Split distinct `port_sniffing` visits whenever the nose withdraws to sniff around the port (`sniffing`) and then re-enters.
- Do not propagate labels across unresolved intervals.


