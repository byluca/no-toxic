# :material-flag-triangle: Milestone 1: Inception & Requirements Engineering

!!! success "Milestone Status: Completed"
    **Objective:** Establish the foundational project structure, define strict system requirements, and outline the business and ethical architecture using the Machine Learning Canvas.

---

## :material-bullseye-arrow: The Problem & Value Proposition

Online communities are frequently targeted by cyberbullying, hate speech, and toxic behavior. Manual moderation is emotionally taxing for human operators and completely unscalable for platforms handling thousands of comments per minute.

!!! abstract "Our Solution"
    We designed an **Automated Pre-Moderation Service**. The ML-enabled system intercepts user-generated content in real-time. Safe content is published seamlessly, while potentially harmful content is flagged, scored, and routed to a human moderator. This drastically reduces the moderation backlog and protects users from immediate exposure to hate speech.

---

## :material-cogs: Technical Requirements & ML Task

To build a robust system, we engineered specific technical requirements based on the **Jigsaw Toxic Comment Classification Challenge**:

- **The ML Task:** A **Multi-label Text Classification** problem. A single comment can simultaneously belong to multiple overlapping categories.
- **The 6 Toxicity Labels:**
    1. `toxic`
    2. `severe_toxic`
    3. `obscene`
    4. `threat`
    5. `insult`
    6. `identity_hate`
- **Latency Constraint:** The inference engine must process and score incoming text within **200 milliseconds** to prevent UX degradation (bottlenecks during comment submission).

---

## :material-scale-balance: Ethics, Fairness & Compliance

Building an AI for moderation requires strict adherence to European regulations and ethical guidelines.

!!! warning "Fairness Constraints & Bias Mitigation"
    The model must not unfairly penalize specific demographic groups. We identified critical fairness constraints:
    - **Contextual Slang & Dialects:** The model must avoid flagging cultural slang (e.g., AAVE) as inherently aggressive.
    - **Protected Identity Terms:** The mere presence of terms related to race, religion, or sexual orientation (e.g., "gay", "muslim", "black") used in a non-offensive, descriptive context must not trigger false positives.

!!! info "EU AI Act & GDPR Compliance"
    To comply with Trustworthy AI guidelines, the system relies on a **Human-in-the-Loop** architecture. The AI acts as a *decision support system*; the final decision to ban a user or permanently delete a comment always rests with a human operator, ensuring human agency and oversight.

---

## :material-image-search: The Machine Learning Canvas

All the requirements, data collection strategies, and impact simulations discussed above have been formalized in our official Machine Learning Canvas.

![Machine Learning Canvas](assets/ml_canvas.png)
