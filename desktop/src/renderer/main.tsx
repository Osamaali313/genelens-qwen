import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";
import { App } from "./App";
import { learningLoopSlots } from "./views/Adapt";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App slots={learningLoopSlots} />
  </StrictMode>
);
