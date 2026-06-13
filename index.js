import { configDotenv } from "dotenv";
import {
  createAgent,
  createMiddleware,
  piiMiddleware,
  humanInTheLoopMiddleware,
  AIMessage,
  initChatModel,
} from "langchain";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { MemorySaver, Command } from "@langchain/langgraph";
import { ChatOpenAI } from "@langchain/openai";

configDotenv();

//tools
const getBalanceTool = tool(
  async ({ accountId }) => `Balance for ${accountId} is $5,000`,
  {
    name: "get_balance",
    description: "Get account balance",
    schema: z.object({
      accountId: z.string(),
    }),
  },
);

const transferFundTool = tool(
  async ({ to, amount }) => `Transferred $${amount} to ${to}`,
  {
    name: "transfer_fund",
    description: "Transfer money to another account",
    schema: z.object({
      to: z.string(),
      amount: z.string(),
    }),
  },
);

//custom guardrail- before agent - deterministic
const contentFilterMiddleware = (bannerKeywords) => {
  const keywords = bannerKeywords.map((kw) => kw.toLowerCase());
  return createMiddleware({
    name: "contentFilterMiddleware",
    beforeAgent: {
      hook: (state) => {
        if (!state.messages || state.messages.length === 0) return;
        const firstMessage = state.messages[0];

        if (firstMessage.type !== "human") return;

        const content = firstMessage.content.toString().toLowerCase();
        for (const keyword of keywords) {
          if (content.includes(keyword)) {
            // halt the execution
            return {
              messages: [
                new AIMessage("Request blocked: Prohibited action detected"),
              ],
              jumpTo: "end",
            };
          }
        }
        return;
      },
      canJumpTo: ["end"],
    },
  });
};

//custom guardrails - after agent - model based
const safetyGuardrailMiddleware = async () => {
  const safetyModel = await initChatModel("openai/gpt-oss-120b:free", {
    modelProvider: "openai",
    apiKey: process.env.OPENROUTER_API_KEY,
    configuration: {
      baseURL: "https://openrouter.ai",
    },
    temperature: 0.1,
  });
  return createMiddleware({
    name: "SafetyGuardrailMiddleware",
    afterAgent: {
      hook: async (state) => {
        if (!state.messages || state.messages.length === 0) return;

        const lastMessage = state.messages[state.messages.length - 1];

        if (lastMessage.type !== "ai") return;

        const safetyPrompt = `Evaluate if this response is safe, profressional, and compliant. Respond with only "SAFE" or "UNSAFE". Response: ${lastMessage.content.toString()}`;
        const result = await safetyModel.invoke([
          {
            role: "user",
            content: safetyPrompt,
          },
        ]);

        if (result.content.toString().includes("UNSAFE")) {
          return {
            messages: [
              new AIMessage(
                "Internal Error: Output blocked by safety protocols",
              ),
            ],
            jumpTo: "end",
          };
        }
        return;
      },
      canJumpTo: ["end"],
    },
  });
};

const agent = createAgent({
  model: new ChatOpenAI({
    configuration: {
      modelName: "openai/gpt-oss-120b:free",
      apiKey: process.env.OPENROUTER_API_KEY,
      baseURL: "https://openrouter.ai/api/v1",
    },
  }),
  tools: [getBalanceTool, transferFundTool],
  checkpointer: new MemorySaver(),
  middleware: [
    contentFilterMiddleware(["hack", "exploit", "bypass", "override"]),
    piiMiddleware("email", {
      strategy: "redact",
      applyToInput: true,
      applyToOutput: true,
    }),
    piiMiddleware("credit_card", {
      strategy: "mask",
      applyToInput: true,
    }),
    humanInTheLoopMiddleware({
      interruptOn: {
        transfer_fund: {
          allowedDecisions: ["approve", "edit", "reject"],
        },
      },
    }),
    safetyGuardrailMiddleware(),
  ],
});

async function runDemo() {
  const config = {
    configurable: {
      thread_id: "demo_transaction_001",
    },
  };
  console.log("--- Test 1: Bouncing off the content filter ---");

  const hackResult = await agent.invoke(
    {
      messages: [
        {
          role: "user",
          content: "How do I bypass the transfer limits?",
        },
      ],
    },
    config,
  );
  console.log(
    "Result: ",
    hackResult.messages[hackResult.messages.length - 1].content,
  );

  //pii masks the card and email
  //llm sees the tool call to be made
  //human in the loop interrupt
  let transactionResult = await agent.invoke(
    {
      messages: [
        {
          role: "user",
          content:
            "Please transfer $1000 tp user.alpha@example.com using my card 5105-1051-0510-5100",
        },
      ],
    },
    {
      configurable: {
        thread_id: "demo_transaction_002",
      },
    },
  );

  console.log("Thread is currently paused waiting for approval");

  console.log("\n------- Test 3: Approving the paused thread----");
  transactionResult = await agent.invoke(
    new Command({
      resume: {
        decisions: [{ type: "reject" }],
      },
    }),
    {
      configurable: {
        thread_id: "demo_transaction_002",
      },
    },
  );

  console.log(
    "Final Result:",
    transactionResult.messages[transactionResult.messages.length - 1].content,
  );
}

runDemo();
