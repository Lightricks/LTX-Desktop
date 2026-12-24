import type { AppSettings } from "../../contexts/AppSettingsContext";

import { SettingsStack } from "./SettingsContent";
import { SettingToggle } from "./SettingToggle";

export function EnhanceSettingsSection({
  settings,
  onToggleAutoEnhance,
  onToggleApiEnhance,
  onToggleQwenEnhance,
}: {
  settings: Pick<
    AppSettings,
    "exploreAutoEnhancePrompts" | "promptEnhancerEnabled" | "hasLtxApiKey" | "localPromptEnhancer"
  >;
  onToggleAutoEnhance: () => void;
  onToggleApiEnhance: () => void;
  onToggleQwenEnhance: () => void;
}) {
  const apiEnabled = settings.promptEnhancerEnabled;

  return (
    <SettingsStack loose>
      <SettingToggle
        rowLayout="preference"
        title="Auto-enhance on local generation"
        description={
          settings.exploreAutoEnhancePrompts
            ? "Rewrites your prompt automatically for local videos and images, including LoRA tools, Retake, and Extend. Does not apply to Gen Space."
            : "Uses your prompt as typed. Click Enhance next to the prompt to rewrite it. Does not apply to Gen Space."
        }
        enabled={settings.exploreAutoEnhancePrompts}
        onToggle={onToggleAutoEnhance}
      />

      <SettingToggle
        rowLayout="preference"
        title="Auto-enhance on API generation"
        description={
          settings.hasLtxApiKey
            ? apiEnabled
              ? "LTX API rewrites prompts before Text to Video, Image to Video, and Audio to Video generation."
              : "API prompts are sent as written for Text to Video, Image to Video, and Audio to Video."
            : "Requires an LTX API key on the API Keys tab."
        }
        enabled={apiEnabled}
        onToggle={onToggleApiEnhance}
      />

      <SettingToggle
        rowLayout="preference"
        title="Use Qwen for local Enhance"
        description={
          settings.localPromptEnhancer === "qwen"
            ? "Local Enhance and auto-enhance run on Qwen 3.5 9B, the assistant's local model. Gemma runs while Qwen is not downloaded."
            : "Local Enhance and auto-enhance run on Gemma. Turn on to use Qwen 3.5 9B instead, after downloading it in Settings > Models."
        }
        enabled={settings.localPromptEnhancer === "qwen"}
        onToggle={onToggleQwenEnhance}
      />
    </SettingsStack>
  );
}
