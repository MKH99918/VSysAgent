**Context:**

Below is a code requirement describing the functionality and logic to be implemented. Based on the requirement, generate a corresponding SysML Activity Diagram using PlantUML syntax.

**Reasoning style:** think briefly and directly. Do not explain PlantUML syntax, do not compare multiple designs, do not narrate line-by-line counting. At most a few short planning notes, then output the final diagram.

---

### Input Content
1. **Code Requirement**:
```{prompt_language}
{dataset_prompt}
```

---

### SysML Activity Diagram Guidelines
1. **Activity Modeling**: Model only the control flow and object flow actually present in the target function, using SysML activity diagram notation.
2. **Actions and Activities**: Represent each computational step as an Action node. Merge consecutive trivial steps instead of listing every line of code.
3. **Control Flow**: Use arrow connectors (`->`) to show sequencing, decisions (`if/then/else`), loops (`while/endwhile`), and merge nodes. Include a decision or loop only when the target function actually contains one.
4. **Object Flow**: Use object nodes `(object)` only when data is genuinely passed between actions.
5. **Partitions**: Use swimlanes only when the requirement clearly involves multiple responsible entities; otherwise omit them.
6. **SysML Stereotypes**: Omit stereotypes (`<<control>>`, `<<object>>`, etc.) unless they carry information needed for implementation.
7. **Guards and Conditions**: Label decision branches with short, task-specific guard conditions.
8. **Start and End**: Always include explicit `start` and `stop` nodes.
9. **Exception Handling**: Model error/exception flows only when the requirement or its tests explicitly require them; do not invent generic input-validation or error branches.

---

### Compactness Requirements (strict)
1. **Model to task complexity**: a simple function must produce a simple diagram. Never add boilerplate validation, logging, or error handling that the requirement does not imply.
2. **Hard length budget**: the diagram must contain **no more than 25 lines** (including `@startuml`/`@enduml`).
3. **One node per logical step**: keep each action description to one short phrase.
4. **Output only the PlantUML block**: no explanations, no comments, no notes outside the code block.

---

**Output Requirement:**

Generate a SysML-compliant PlantUML activity diagram that accurately reflects the behavior described in the code requirement, within the 25-line budget.

```plantuml
@startuml
!theme plain
skinparam activityDiamondBackgroundColor white

start
:Action description;
if (condition) then (yes)
  :branch action;
else (no)
  :alternative action;
endif
stop
@enduml
```
