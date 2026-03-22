import * as vscode from 'vscode';
import { GatewayClient, StreamingChatResult } from './client';
import { GatewayConfig, OpenAIChatCompletionRequest } from './types';
import { ThinkingParser } from './thinking';

/**
 * Language model provider for OpenAI-compatible inference servers
 */
export class GatewayProvider implements vscode.LanguageModelChatProvider {
  private static readonly DEFAULT_MAX_CONTEXT_TOKENS = 44544;
  private static readonly DEFAULT_MAX_OUTPUT_TOKENS = 8192;
  private static readonly DEFAULT_REQUEST_TIMEOUT_MS = 60000;
  private static readonly QWEN_COMPATIBLE_TOOL_NAMES = new Set([
    'file_search',
    'get_changed_files',
    'get_errors',
    'grep_search',
    'insert_edit_into_file',
    'list_dir',
    'manage_todo_list',
    'memory',
    'read_file',
    'replace_string_in_file',
    'run_in_terminal',
    'semantic_search',
    'terminal_last_command',
    'terminal_selection',
    'test_failure',
    'vscode_askQuestions',
    'vscode_listCodeUsages',
    'vscode_renameSymbol',
  ]);
  private readonly client: GatewayClient;
  private config: GatewayConfig;
  private readonly outputChannel: vscode.OutputChannel;
  // Store tool schemas for the current request to fill missing required properties
  private readonly currentToolSchemas: Map<string, unknown> = new Map();
  // Track if we've shown the welcome notification this session
  private hasShownWelcomeNotification = false;
  // Track if we've shown the request-routing notification this session
  private hasShownRequestRoutingNotification = false;
  // Track if we've shown the development-mode notification this session
  private hasShownDevelopmentModeNotification = false;

  constructor(private readonly context: vscode.ExtensionContext) {
    const channelName = context.extensionMode === vscode.ExtensionMode.Development
      ? 'GitHub Copilot LLM Gateway (Dev)'
      : 'GitHub Copilot LLM Gateway';
    this.outputChannel = vscode.window.createOutputChannel(channelName);
    this.config = this.loadConfig();
    this.client = new GatewayClient(this.config);

    // Watch for configuration changes
    context.subscriptions.push(
      vscode.workspace.onDidChangeConfiguration((e: vscode.ConfigurationChangeEvent) => {
        if (e.affectsConfiguration('github.copilot.llm-gateway')) {
          this.outputChannel.appendLine('Configuration changed, reloading...');
          this.reloadConfig();
        }
      })
    );
  }

  /**
   * Whether the extension is running as a local development build.
   */
  public isDevelopmentMode(): boolean {
    return this.context.extensionMode === vscode.ExtensionMode.Development;
  }

  /**
   * Emit a visible development-mode marker so it is obvious which build is active.
   */
  public showDevelopmentModeBanner(): void {
    if (!this.isDevelopmentMode() || this.hasShownDevelopmentModeNotification) {
      return;
    }

    this.hasShownDevelopmentModeNotification = true;
    const extensionVersion = this.context.extension.packageJSON.version as string | undefined;
    this.outputChannel.appendLine(`=== LOCAL DEVELOPMENT BUILD ACTIVE: version=${extensionVersion || 'unknown'} ===`);
    this.showOutputChannel();

    vscode.window.showInformationMessage(
      `GitHub Copilot LLM Gateway local development build active${extensionVersion ? ` (v${extensionVersion})` : ''}.`,
      'Open Output'
    ).then((selection: string | undefined) => {
      if (selection === 'Open Output') {
        this.showOutputChannel();
      }
    });
  }

  /**
   * Map VS Code message role to OpenAI role string
   */
  private mapRole(role: vscode.LanguageModelChatMessageRole): string {
    if (role === vscode.LanguageModelChatMessageRole.User) {
      return 'user';
    }
    if (role === vscode.LanguageModelChatMessageRole.Assistant) {
      return 'assistant';
    }
    return 'user';
  }

  /**
   * Convert a tool result part to OpenAI format
   */
  private convertToolResultPart(part: vscode.LanguageModelToolResultPart): Record<string, unknown> {
    return {
      tool_call_id: part.callId,
      role: 'tool',
      content: typeof part.content === 'string' ? part.content : JSON.stringify(part.content),
    };
  }

  /**
   * Convert a tool call part to OpenAI format
   */
  private convertToolCallPart(part: vscode.LanguageModelToolCallPart): Record<string, unknown> {
    return {
      id: part.callId,
      type: 'function',
      function: {
        name: part.name,
        arguments: JSON.stringify(part.input),
      },
    };
  }

  // Helper method: convertMessages (kept for potential future use)
  private convertMessages(messages: readonly vscode.LanguageModelChatMessage[]): Record<string, unknown>[] {
    const openAIMessages: Record<string, unknown>[] = [];

    for (const msg of messages) {
      const role = this.mapRole(msg.role);
      const toolResults: Record<string, unknown>[] = [];
      const toolCalls: Record<string, unknown>[] = [];
      let textContent = '';

      for (const part of msg.content) {
        if (part instanceof vscode.LanguageModelTextPart) {
          textContent += part.value;
        } else if (part instanceof vscode.LanguageModelToolResultPart) {
          toolResults.push(this.convertToolResultPart(part));
        } else if (part instanceof vscode.LanguageModelToolCallPart) {
          toolCalls.push(this.convertToolCallPart(part));
        }
      }

      if (toolCalls.length > 0) {
        openAIMessages.push({ role: 'assistant', content: textContent || null, tool_calls: toolCalls });
      } else if (toolResults.length > 0) {
        openAIMessages.push(...toolResults);
      } else if (textContent) {
        openAIMessages.push({ role, content: textContent });
      }
    }

    return openAIMessages;
  }

  // Helper method: buildRequestOptions
  private buildRequestOptions(
    model: vscode.LanguageModelChatInformation,
    openAIMessages: any[],
    estimatedInputTokens: number
  ): any {
    const modelMaxContext = this.config.defaultMaxTokens || GatewayProvider.DEFAULT_MAX_CONTEXT_TOKENS;
    const bufferTokens = 128;
    let safeMaxOutputTokens = Math.min(
      this.config.defaultMaxOutputTokens || GatewayProvider.DEFAULT_MAX_OUTPUT_TOKENS,
      Math.floor(modelMaxContext - estimatedInputTokens - bufferTokens)
    );
    if (safeMaxOutputTokens < 64) {
      safeMaxOutputTokens = Math.max(64, Math.floor((this.config.defaultMaxOutputTokens || GatewayProvider.DEFAULT_MAX_OUTPUT_TOKENS) / 2));
    }

    this.outputChannel.appendLine(
      `Token estimate: input=${estimatedInputTokens}, model_context=${modelMaxContext}, chosen_max_tokens=${safeMaxOutputTokens}`
    );

    const requestOptions: any = {
      model: model.id,
      messages: openAIMessages,
      max_tokens: safeMaxOutputTokens,
      temperature: 0.7,
    };

    return requestOptions;
  }

  // Helper method: addTooling
  private addTooling(
    requestOptions: any,
    options: vscode.ProvideLanguageModelChatResponseOptions
  ): void {
    if (this.config.enableToolCalling && options.tools && options.tools.length > 0) {
      requestOptions.tools = options.tools.map((tool) => ({
        type: 'function',
        function: {
          name: tool.name,
          description: tool.description,
          parameters: tool.inputSchema,
        },
      }));

      if (options.toolMode !== undefined) {
        requestOptions.tool_choice = options.toolMode === vscode.LanguageModelChatToolMode.Required ? 'required' : 'auto';
      }

      requestOptions.parallel_tool_calls = this.config.parallelToolCalling;
      this.outputChannel.appendLine(`Sending ${requestOptions.tools.length} tools to model (parallel: ${this.config.parallelToolCalling})`);
    }
  }

  /**
   * Get default value for a JSON schema type
   */
  private getDefaultForType(schema: Record<string, unknown> | null | undefined): unknown {
    if (!schema?.type) {
      return null;
    }

    switch (schema.type) {
      case 'string':
        return schema.default ?? '';
      case 'number':
      case 'integer':
        return schema.default ?? 0;
      case 'boolean':
        return schema.default ?? false;
      case 'array':
        return schema.default ?? [];
      case 'object':
        return schema.default ?? {};
      case 'null':
        return null;
      default:
        // Handle union types like ["string", "null"]
        if (Array.isArray(schema.type)) {
          if (schema.type.includes('null')) {
            return null;
          }
          // Use first non-null type
          for (const t of schema.type) {
            if (t !== 'null') {
              return this.getDefaultForType({ ...schema, type: t });
            }
          }
        }
        return null;
    }
  }

  /**
   * Detect models that need a reduced tool surface and stricter tool-calling behavior.
   */
  private isQwenCompatibilityMode(modelId: string): boolean {
    return modelId.toLowerCase().startsWith('qwen/');
  }

  /**
   * Qwen performs better with a smaller set of core coding tools.
   */
  private filterToolsForModel(
    model: vscode.LanguageModelChatInformation,
    tools: readonly vscode.LanguageModelChatTool[]
  ): readonly vscode.LanguageModelChatTool[] {
    if (!this.isQwenCompatibilityMode(model.id)) {
      return tools;
    }

    const filteredTools = tools.filter((tool) => GatewayProvider.QWEN_COMPATIBLE_TOOL_NAMES.has(tool.name));
    this.outputChannel.appendLine(
      `QWEN COMPAT MODE: filtered tools from ${tools.length} to ${filteredTools.length} and will disable parallel tool calls`
    );
    return filteredTools;
  }

  /**
   * Provide safer defaults for tool arguments that must never be zero or empty placeholders.
   */
  private getToolSpecificDefaultValue(
    toolName: string,
    requiredProp: string,
    currentArgs: Record<string, unknown>,
    schema: Record<string, unknown> | undefined
  ): unknown {
    if (toolName === 'read_file') {
      if (requiredProp === 'startLine') {
        return 1;
      }
      if (requiredProp === 'endLine') {
        const startLine = typeof currentArgs.startLine === 'number' && currentArgs.startLine > 0
          ? Math.floor(currentArgs.startLine)
          : 1;
        return startLine + 199;
      }
    }

    return this.getDefaultForType(schema);
  }

  /**
   * Normalize tool arguments after parsing/autofill so obviously invalid values are repaired.
   */
  private normalizeToolArguments(toolName: string, args: Record<string, unknown>): Record<string, unknown> {
    if (toolName !== 'read_file') {
      return args;
    }

    const normalizedArgs = { ...args };
    const rawStartLine = typeof normalizedArgs.startLine === 'number' ? normalizedArgs.startLine : Number(normalizedArgs.startLine);
    const startLine = Number.isFinite(rawStartLine) && rawStartLine > 0 ? Math.floor(rawStartLine) : 1;
    const rawEndLine = typeof normalizedArgs.endLine === 'number' ? normalizedArgs.endLine : Number(normalizedArgs.endLine);
    const endLine = Number.isFinite(rawEndLine) && rawEndLine >= startLine ? Math.floor(rawEndLine) : startLine + 199;

    normalizedArgs.startLine = startLine;
    normalizedArgs.endLine = endLine;

    if (startLine !== args.startLine || endLine !== args.endLine) {
      this.outputChannel.appendLine(`  NORMALIZED read_file arguments: startLine=${startLine}, endLine=${endLine}`);
    }

    return normalizedArgs;
  }

  /**
   * Fill in missing required properties with default values based on the tool schema
   */
  private fillMissingRequiredProperties(args: Record<string, unknown>, toolName: string, toolSchema: Record<string, unknown> | null | undefined): Record<string, unknown> {
    if (!toolSchema?.required || !Array.isArray(toolSchema.required)) {
      return args;
    }

    const properties = (toolSchema.properties || {}) as Record<string, Record<string, unknown>>;
    const filledArgs = { ...args };
    const filledProperties: string[] = [];

    for (const requiredProp of toolSchema.required as string[]) {
      if (!(requiredProp in filledArgs)) {
        const propSchema = properties[requiredProp];
        const defaultValue = this.getToolSpecificDefaultValue(toolName, requiredProp, filledArgs, propSchema);
        filledArgs[requiredProp] = defaultValue;
        filledProperties.push(`${requiredProp}=${JSON.stringify(defaultValue)}`);
      }
    }

    if (filledProperties.length > 0) {
      this.outputChannel.appendLine(`  AUTO-FILLED missing required properties: ${filledProperties.join(', ')}`);
    }

    return this.normalizeToolArguments(toolName, filledArgs);
  }

  /**
   * Estimate token count for a message
   */
  private estimateMessageTokens(message: any): number {
    let text = '';
    if (typeof message.content === 'string') {
      text = message.content;
    } else if (message.content) {
      text = JSON.stringify(message.content);
    }
    if (message.tool_calls) {
      text += JSON.stringify(message.tool_calls);
    }
    // Rough estimate: ~4 characters per token
    return Math.ceil(text.length / 4);
  }

  /**
   * Truncate messages to fit within a token limit.
   * Strategy: Keep the first message (usually system prompt) and the most recent messages.
   * Remove older messages from the middle of the conversation.
   */
  private truncateMessagesToFit(messages: any[], maxTokens: number): any[] {
    if (messages.length === 0) {
      return messages;
    }

    // Calculate total tokens
    let totalTokens = 0;
    const messageTokens: number[] = [];
    for (const msg of messages) {
      const tokens = this.estimateMessageTokens(msg);
      messageTokens.push(tokens);
      totalTokens += tokens;
    }

    // If we're within limits, return as-is
    if (totalTokens <= maxTokens) {
      return messages;
    }

    this.outputChannel.appendLine(`Context overflow: ${totalTokens} tokens > ${maxTokens} limit. Truncating...`);

    // Strategy: Keep first message (system) and as many recent messages as possible
    const result: any[] = [];
    let usedTokens = 0;

    // Always keep the first message if it exists (usually system prompt)
    if (messages.length > 0) {
      result.push(messages[0]);
      usedTokens += messageTokens[0];
    }

    // Work backwards from the end, adding messages until we hit the limit
    const recentMessages: any[] = [];
    for (let i = messages.length - 1; i > 0; i--) {
      const msgTokens = messageTokens[i];
      if (usedTokens + msgTokens <= maxTokens) {
        recentMessages.unshift(messages[i]);
        usedTokens += msgTokens;
      } else {
        // Stop when we can't fit more messages
        break;
      }
    }

    // Combine first message with recent messages
    result.push(...recentMessages);

    this.outputChannel.appendLine(`Truncated: kept ${result.length}/${messages.length} messages, ~${usedTokens} tokens`);

    return result;
  }

  /**
   * Count occurrences of a character in a string
   */
  private countChar(str: string, char: string): number {
    // Escape regex special characters in the search char
    const escapePattern = /[.*+?^${}()|[\]\\]/g;
    const escapedChar = char.replaceAll(escapePattern, String.raw`\$&`);
    const regex = new RegExp(escapedChar, 'g');
    let count = 0;
    while (regex.exec(str) !== null) {
      count++;
    }
    return count;
  }

  /**
   * Balance unclosed braces/brackets in a JSON string
   */
  private balanceBrackets(str: string): string {
    let result = str;
    const missingBrackets = this.countChar(result, '[') - this.countChar(result, ']');
    const missingBraces = this.countChar(result, '{') - this.countChar(result, '}');

    result += ']'.repeat(Math.max(0, missingBrackets));
    result += '}'.repeat(Math.max(0, missingBraces));

    return result;
  }

  /**
   * Attempt to repair truncated or malformed JSON arguments
   */
  private tryRepairJson(jsonStr: string): unknown {
    if (!jsonStr || jsonStr.trim() === '') {
      return {};
    }

    // First, try direct parse
    try {
      return JSON.parse(jsonStr);
    } catch {
      // Continue to repair attempts
    }

    // Attempt repairs for common issues
    let repaired = jsonStr.trim();

    // Fix missing closing brackets/braces
    repaired = this.balanceBrackets(repaired);

    // Fix trailing comma before closing brace/bracket
    repaired = repaired.replaceAll(/,\s*([}\]])/g, '$1');

    // Fix truncated string value - close the string if odd number of quotes
    if (this.countChar(repaired, '"') % 2 !== 0) {
      repaired += '"';
      repaired = this.balanceBrackets(repaired);
    }

    try {
      return JSON.parse(repaired);
    } catch {
      this.outputChannel.appendLine(`JSON repair failed. Original: ${jsonStr}`);
      this.outputChannel.appendLine(`Repaired attempt: ${repaired}`);
      return null;
    }
  }

  // Helper method: streamChatCompletion (updated for new client interface)
  private async streamChatCompletion(
    requestOptions: any,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken
  ): Promise<void> {
    this.outputChannel.appendLine(`Streaming chat completion...`);
    let totalContent = '';
    let totalToolCalls = 0;
    let totalTextParts = 0;
    let hadThinking = false;
    const parser = new ThinkingParser();
    let inReasoningField = false;

    for await (const chunk of this.client.streamChatCompletion(requestOptions, token)) {
      if (token.isCancellationRequested) {
        break;
      }

      // reasoning_content field (LM Studio / DeepSeek-R1 structured output)
      if (chunk.reasoning_content) {
        hadThinking = true;
        inReasoningField = true;
        progress.report(new vscode.LanguageModelThinkingPart(chunk.reasoning_content));
      }

      // text content — may contain raw <thinking> tags
      if (chunk.content) {
        // Close the structured reasoning field when text content starts
        if (inReasoningField) {
          inReasoningField = false;
          progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
        }
        totalContent += chunk.content;
        for (const piece of parser.process(chunk.content)) {
          if (piece.t === 'T') {
            hadThinking = true;
            progress.report(new vscode.LanguageModelThinkingPart(piece.c));
          } else if (piece.t === 'E') {
            progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
          } else if (piece.c) {
            totalTextParts++;
            progress.report(new vscode.LanguageModelTextPart(piece.c));
          }
        }
      }

      // Process finished tool calls (fully accumulated by client)
      if (chunk.finished_tool_calls && chunk.finished_tool_calls.length > 0) {
        for (const toolCall of chunk.finished_tool_calls) {
          totalToolCalls++;
          this.outputChannel.appendLine(`Tool call received: id=${toolCall.id}, name=${toolCall.name}`);
          this.outputChannel.appendLine(`  Raw arguments: ${toolCall.arguments.substring(0, 500)}${toolCall.arguments.length > 500 ? '...' : ''}`);

          let args = this.tryRepairJson(toolCall.arguments) as Record<string, unknown> | null;

          if (args === null) {
            this.outputChannel.appendLine(`ERROR: Failed to parse tool call arguments for ${toolCall.name}`);
            this.outputChannel.appendLine(`  Full arguments: ${toolCall.arguments}`);
            args = {};
          }

          progress.report(new vscode.LanguageModelToolCallPart(
            toolCall.id,
            toolCall.name,
            args as object
          ));
        }
      }
    }

    // Flush any remaining buffered content from the parser
    let thinkingForceClosed = false;
    for (const piece of parser.flush()) {
      if (piece.t === 'T') {
        hadThinking = true;
        progress.report(new vscode.LanguageModelThinkingPart(piece.c));
      } else if (piece.t === 'E') {
        thinkingForceClosed = true;
        progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
      } else if (piece.c) {
        totalTextParts++;
        progress.report(new vscode.LanguageModelTextPart(piece.c));
      }
    }

    if (inReasoningField) {
      progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
    }

    // If thinking was force-closed (stream ended inside a think block, e.g. token limit
    // reached during thinking), emit a fallback text part so Copilot Chat shows the response.
    if (thinkingForceClosed && totalTextParts === 0 && totalToolCalls === 0) {
      progress.report(new vscode.LanguageModelTextPart(
        '*(The model ran out of output tokens while thinking and could not produce a response. ' +
        'Try increasing the context length or max output tokens in LM Studio, ' +
        'or disable thinking for this model.)*'
      ));
    }

    this.outputChannel.appendLine(`Completed chat request, received ${totalContent.length} chars, ${totalTextParts} text parts, ${totalToolCalls} tool calls`);
  }

  /**
   * Provide language model information - fetches available models from inference server
   */
  async provideLanguageModelChatInformation(
    options: { silent: boolean; },
    token: vscode.CancellationToken
  ): Promise<vscode.LanguageModelChatInformation[]> {
    try {
      this.outputChannel.appendLine('Fetching models from inference server...');
      const response = await this.client.fetchModels();

      const models = response.data.map((model) => {
        const modelInfo: vscode.LanguageModelChatInformation = {
          id: model.id,
          name: model.id,
          family: 'llm-gateway',
          maxInputTokens: this.config.defaultMaxTokens,
          maxOutputTokens: this.config.defaultMaxOutputTokens,
          version: '1.0.0',
          capabilities: {
            toolCalling: this.config.enableToolCalling
          },
        };

        return modelInfo;
      });

      this.outputChannel.appendLine(`Found ${models.length} models: ${models.map(m => m.id).join(', ')}`);
      return models;
    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : String(error);
      this.outputChannel.appendLine(`ERROR: Failed to fetch models: ${errorMessage}`); if (!options.silent) {
        vscode.window.showErrorMessage(
          `GitHub Copilot LLM Gateway: Failed to fetch models. ${errorMessage}`,
          'Open Settings'
        ).then((selection: string | undefined) => {
          if (selection === 'Open Settings') {
            vscode.commands.executeCommand('workbench.action.openSettings', 'github.copilot.llm-gateway');
          }
        });
      }

      return [];
    }
  }

  /**
   * Process a message part using duck-typing for older VS Code versions
   */
  private processPartDuckTyped(
    part: unknown,
    toolResults: Record<string, unknown>[],
    toolCalls: Record<string, unknown>[]
  ): void {
    const anyPart = part as Record<string, unknown>;
    if ('callId' in anyPart && 'content' in anyPart && !('name' in anyPart)) {
      this.outputChannel.appendLine(`  Found tool result (duck-typed): callId=${anyPart.callId}`);
      toolResults.push({
        tool_call_id: anyPart.callId,
        role: 'tool',
        content: typeof anyPart.content === 'string' ? anyPart.content : JSON.stringify(anyPart.content),
      });
    } else if ('callId' in anyPart && 'name' in anyPart && 'input' in anyPart) {
      this.outputChannel.appendLine(`  Found tool call (duck-typed): callId=${anyPart.callId}, name=${anyPart.name}`);
      toolCalls.push({
        id: anyPart.callId,
        type: 'function',
        function: { name: anyPart.name, arguments: JSON.stringify(anyPart.input) },
      });
    }
  }

  /**
   * Convert a single VS Code message to OpenAI format with logging
   */
  private convertSingleMessageWithLogging(msg: vscode.LanguageModelChatMessage): Record<string, unknown>[] {
    const role = this.mapRole(msg.role);
    const toolResults: Record<string, unknown>[] = [];
    const toolCalls: Record<string, unknown>[] = [];
    let textContent = '';

    for (const part of msg.content) {
      if (part instanceof vscode.LanguageModelTextPart) {
        textContent += part.value;
      } else if (part instanceof vscode.LanguageModelToolResultPart) {
        this.outputChannel.appendLine(`  Found tool result: callId=${part.callId}`);
        toolResults.push(this.convertToolResultPart(part));
      } else if (part instanceof vscode.LanguageModelToolCallPart) {
        this.outputChannel.appendLine(`  Found tool call: callId=${part.callId}, name=${part.name}`);
        toolCalls.push(this.convertToolCallPart(part));
      } else {
        this.processPartDuckTyped(part, toolResults, toolCalls);
      }
    }

    const result: Record<string, unknown>[] = [];
    if (toolCalls.length > 0) {
      result.push({ role: 'assistant', content: textContent || null, tool_calls: toolCalls });
    } else if (toolResults.length > 0) {
      result.push(...toolResults);
    } else if (textContent) {
      result.push({ role, content: textContent });
    }
    return result;
  }

  /**
   * Calculate safe max output tokens based on input estimate
   */
  private calculateSafeMaxOutputTokens(estimatedInputTokens: number, toolsOverhead: number): number {
    const modelMaxContext = this.config.defaultMaxTokens || GatewayProvider.DEFAULT_MAX_CONTEXT_TOKENS;
    const totalEstimatedTokens = estimatedInputTokens + toolsOverhead;
    const conservativeInputEstimate = Math.ceil(totalEstimatedTokens * 1.2);
    const bufferTokens = 256;

    let safeMaxOutputTokens = Math.min(
      this.config.defaultMaxOutputTokens || GatewayProvider.DEFAULT_MAX_OUTPUT_TOKENS,
      Math.floor(modelMaxContext - conservativeInputEstimate - bufferTokens)
    );

    return Math.max(64, safeMaxOutputTokens);
  }

  /**
   * Build tools configuration for request
   */
  private buildToolsConfig(
    model: vscode.LanguageModelChatInformation,
    options: vscode.ProvideLanguageModelChatResponseOptions
  ): Record<string, unknown>[] | undefined {
    if (!this.config.enableToolCalling || !options.tools || options.tools.length === 0) {
      return undefined;
    }

    const filteredTools = this.filterToolsForModel(model, options.tools);
    if (filteredTools.length === 0) {
      this.outputChannel.appendLine(`WARNING: No compatible tools remain for model ${model.id}`);
      return undefined;
    }

    this.currentToolSchemas.clear();

    return filteredTools.map((tool) => {
      this.outputChannel.appendLine(`Tool: ${tool.name}`);
      this.outputChannel.appendLine(`  Description: ${tool.description?.substring(0, 100) || 'none'}...`);

      const schema = tool.inputSchema as Record<string, unknown> | undefined;
      this.currentToolSchemas.set(tool.name, schema);

      if (schema?.required && Array.isArray(schema.required)) {
        this.outputChannel.appendLine(`  Required properties: ${(schema.required as string[]).join(', ')}`);
      }

      return {
        type: 'function',
        function: { name: tool.name, description: tool.description, parameters: tool.inputSchema },
      };
    });
  }

  /**
   * Determine whether parallel tool calls should be enabled for the selected model.
   */
  private shouldUseParallelToolCalls(modelId: string): boolean {
    return this.config.parallelToolCalling && !this.isQwenCompatibilityMode(modelId);
  }

  /**
   * Process a single tool call from the stream
   */
  private processToolCall(
    toolCall: { id: string; name: string; arguments: string },
    progress: vscode.Progress<vscode.LanguageModelResponsePart>
  ): void {
    this.outputChannel.appendLine(`\n=== TOOL CALL RECEIVED ===`);
    this.outputChannel.appendLine(`  ID: ${toolCall.id}`);
    this.outputChannel.appendLine(`  Name: ${toolCall.name}`);
    this.outputChannel.appendLine(`  Raw arguments: ${toolCall.arguments.substring(0, 1000)}${toolCall.arguments.length > 1000 ? '...' : ''}`);

    let args = this.tryRepairJson(toolCall.arguments) as Record<string, unknown> | null;

    if (args === null) {
      this.outputChannel.appendLine(`  ERROR: Failed to parse tool call arguments`);
      this.outputChannel.appendLine(`  Full arguments: ${toolCall.arguments}`);
      args = {};
    } else {
      const argKeys = Object.keys(args);
      this.outputChannel.appendLine(`  Parsed argument keys: ${argKeys.length > 0 ? argKeys.join(', ') : '(none)'}`);
    }

    const toolSchema = this.currentToolSchemas.get(toolCall.name) as Record<string, unknown> | undefined;
    if (toolSchema) {
      args = this.fillMissingRequiredProperties(args, toolCall.name, toolSchema);
    }

    this.outputChannel.appendLine(`=== END TOOL CALL ===\n`);
    progress.report(new vscode.LanguageModelToolCallPart(toolCall.id, toolCall.name, args));
  }

  /**
   * Handle empty response from model
   */
  private async handleEmptyResponse(
    model: vscode.LanguageModelChatInformation,
    inputText: string,
    messageCount: number,
    toolCount: number,
    token: vscode.CancellationToken,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>
  ): Promise<void> {
    const inputTokenCount = await this.provideTokenCount(model, inputText, token);
    const modelMaxContext = this.config.defaultMaxTokens || GatewayProvider.DEFAULT_MAX_CONTEXT_TOKENS;

    this.outputChannel.appendLine(`WARNING: Model returned empty response with no tool calls.`);
    this.outputChannel.appendLine(`  Input tokens estimated: ${inputTokenCount}`);
    this.outputChannel.appendLine(`  Messages in conversation: ${messageCount}`);
    this.outputChannel.appendLine(`  Tools provided: ${toolCount}`);

    const errorHint = toolCount > 0
      ? `The model returned an empty response. This typically indicates the model failed to generate valid output with tool calling enabled. Check the inference server logs for errors.`
      : `The model returned an empty response. Check the inference server logs for details.`;

    this.outputChannel.appendLine(`  Issue: ${errorHint}`);

    const errorMessage = `I was unable to generate a response. ${errorHint}\n\n` +
      `Diagnostic info:\n- Model: ${model.id}\n- Tools provided: ${toolCount}\n` +
      `- Estimated input tokens: ${inputTokenCount}\n- Context limit: ${modelMaxContext}\n\n` +
      `Check the "GitHub Copilot LLM Gateway" output panel for detailed logs.`;

    this.showOutputChannel();
    progress.report(new vscode.LanguageModelTextPart(errorMessage));
  }

  /**
   * Handle reasoning-only responses that exhausted output tokens before emitting answer text
   */
  private async handleReasoningBudgetExhausted(
    model: vscode.LanguageModelChatInformation,
    inputText: string,
    chosenMaxTokens: number,
    token: vscode.CancellationToken,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>
  ): Promise<void> {
    const inputTokenCount = await this.provideTokenCount(model, inputText, token);
    const modelMaxContext = this.config.defaultMaxTokens || GatewayProvider.DEFAULT_MAX_CONTEXT_TOKENS;

    this.outputChannel.appendLine('WARNING: Model exhausted output budget during reasoning before emitting answer text.');
    this.outputChannel.appendLine(`  Estimated input tokens: ${inputTokenCount}`);
    this.outputChannel.appendLine(`  Configured context limit: ${modelMaxContext}`);
    this.outputChannel.appendLine(`  Chosen max output tokens: ${chosenMaxTokens}`);

    const errorMessage =
      'The model used its output budget on reasoning and did not emit a final answer.\n\n' +
      `Diagnostic info:\n- Model: ${model.id}\n- Estimated input tokens: ${inputTokenCount}\n` +
      `- Configured context limit: ${modelMaxContext}\n- Chosen max output tokens: ${chosenMaxTokens}\n\n` +
      'What to try:\n' +
      '- Increase github.copilot.llm-gateway.defaultMaxOutputTokens\n' +
      '- Reduce the amount of pasted context\n' +
      '- Use a non-reasoning model for long-context chat\n' +
      '- Increase LM Studio context length if the runtime supports it\n\n' +
      'Check the GitHub Copilot LLM Gateway output panel for detailed logs.';

    this.showOutputChannel();
    progress.report(new vscode.LanguageModelTextPart(errorMessage));
  }

  /**
   * Handle completions that produce no renderable text or tool calls.
   */
  private async handleNoRenderableResponse(
    model: vscode.LanguageModelChatInformation,
    inputText: string,
    chosenMaxTokens: number,
    finishReason: string | undefined,
    hadThinking: boolean,
    token: vscode.CancellationToken,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>
  ): Promise<void> {
    const inputTokenCount = await this.provideTokenCount(model, inputText, token);
    const modelMaxContext = this.config.defaultMaxTokens || GatewayProvider.DEFAULT_MAX_CONTEXT_TOKENS;

    this.outputChannel.appendLine('WARNING: Request completed with no renderable response parts.');
    this.outputChannel.appendLine(`  Estimated input tokens: ${inputTokenCount}`);
    this.outputChannel.appendLine(`  Configured context limit: ${modelMaxContext}`);
    this.outputChannel.appendLine(`  Chosen max output tokens: ${chosenMaxTokens}`);
    this.outputChannel.appendLine(`  Finish reason: ${finishReason || 'unknown'}`);
    this.outputChannel.appendLine(`  Had thinking output: ${hadThinking}`);

    const likelyCause = hadThinking
      ? 'The model produced reasoning output but never emitted a final answer.'
      : 'The model completed without returning text, tool calls, or a structured error.';

    const errorMessage =
      `${likelyCause}\n\n` +
      `Diagnostic info:\n- Model: ${model.id}\n- Estimated input tokens: ${inputTokenCount}\n` +
      `- Configured context limit: ${modelMaxContext}\n- Chosen max output tokens: ${chosenMaxTokens}\n` +
      `- Finish reason: ${finishReason || 'unknown'}\n\n` +
      'Check the GitHub Copilot LLM Gateway output panel for detailed logs.';

    this.showOutputChannel();
    progress.report(new vscode.LanguageModelTextPart(errorMessage));
  }

  /**
   * Reveal the extension output channel for errors and degraded responses
   */
  private showOutputChannel(): void {
    this.outputChannel.show(true);
  }

  /**
   * Public wrapper used by commands to reveal the output channel.
   */
  public revealOutputChannel(): void {
    this.outputChannel.appendLine(`=== OUTPUT OPENED MANUALLY: ${new Date().toISOString()} ===`);
    this.showOutputChannel();
  }

  /**
   * Mark the start of a request so it is obvious this provider is active.
   */
  private showRequestStartDiagnostics(modelId: string): void {
    this.outputChannel.appendLine(`=== CHAT REQUEST START: model=${modelId}, time=${new Date().toISOString()} ===`);
    this.showOutputChannel();

    if (!this.hasShownRequestRoutingNotification) {
      this.hasShownRequestRoutingNotification = true;
      vscode.window.showInformationMessage(
        `GitHub Copilot LLM Gateway is handling chat requests for ${modelId}.`,
        'Open Output'
      ).then((selection: string | undefined) => {
        if (selection === 'Open Output') {
          this.showOutputChannel();
        }
      });
    }
  }

  /**
   * Append a one-line diagnostic summary for the current request
   */
  private appendRequestSummary(
    estimatedInputTokens: number,
    chosenMaxTokens: number,
    truncated: boolean,
    finishReason: string
  ): void {
    this.outputChannel.appendLine(
      `REQUEST SUMMARY: input_tokens=${estimatedInputTokens}, chosen_max_tokens=${chosenMaxTokens}, truncated=${truncated ? 'yes' : 'no'}, finish_reason=${finishReason}`
    );
  }

  /**
   * Retry once with a plain final-answer instruction when the model stops after reasoning with no answer.
   */
  private async retryFinalAnswerOnly(
    requestOptions: Record<string, unknown>,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken
  ): Promise<{ totalTextParts: number; totalContentLength: number; finishReason?: string }> {
    const retryMessages = [
      ...((requestOptions.messages as Record<string, unknown>[]) || []),
      {
        role: 'user',
        content: 'Return the final answer to the user in plain text only. Do not call tools. Do not include reasoning or analysis.',
      },
    ];

    const retryRequestOptions: Record<string, unknown> = {
      ...requestOptions,
      messages: retryMessages,
      temperature: 0,
      max_tokens: Math.min(Number(requestOptions.max_tokens) || GatewayProvider.DEFAULT_MAX_OUTPUT_TOKENS, GatewayProvider.DEFAULT_MAX_OUTPUT_TOKENS),
    };

    delete retryRequestOptions.tools;
    delete retryRequestOptions.tool_choice;
    delete retryRequestOptions.parallel_tool_calls;

    this.outputChannel.appendLine('RETRY: Request produced no renderable output. Retrying once for final answer only, with tools disabled.');

    let totalContentLength = 0;
    let totalTextParts = 0;
    let finishReason: string | undefined;
    const parser = new ThinkingParser();
    let inReasoningField = false;

    for await (const chunk of this.client.streamChatCompletion(retryRequestOptions as unknown as OpenAIChatCompletionRequest, token) as AsyncGenerator<StreamingChatResult, void, unknown>) {
      if (token.isCancellationRequested) {
        break;
      }

      if (chunk.finish_reason) {
        finishReason = chunk.finish_reason;
      }

      if (chunk.reasoning_content) {
        inReasoningField = true;
      }

      if (chunk.content) {
        if (inReasoningField) {
          inReasoningField = false;
          progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
        }

        totalContentLength += chunk.content.length;
        for (const piece of parser.process(chunk.content)) {
          if (piece.t === 'E') {
            progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
          } else if (piece.t === 't' && piece.c) {
            totalTextParts++;
            progress.report(new vscode.LanguageModelTextPart(piece.c));
          }
        }
      }
    }

    for (const piece of parser.flush()) {
      if (piece.t === 'E') {
        progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
      } else if (piece.t === 't' && piece.c) {
        totalTextParts++;
        progress.report(new vscode.LanguageModelTextPart(piece.c));
      }
    }

    this.outputChannel.appendLine(`RETRY RESULT: content_chars=${totalContentLength}, text_parts=${totalTextParts}, finish_reason=${finishReason || 'unknown'}`);

    return { totalTextParts, totalContentLength, finishReason };
  }

  /**
   * Handle chat request error
   */
  private handleChatError(
    error: unknown,
    diagnostics?: {
      estimatedInputTokens: number;
      chosenMaxTokens: number;
      truncated: boolean;
    }
  ): never {
    const errorMessage = error instanceof Error ? error.message : String(error);
    const errorStack = error instanceof Error ? error.stack : '';

    if (diagnostics) {
      this.appendRequestSummary(
        diagnostics.estimatedInputTokens,
        diagnostics.chosenMaxTokens,
        diagnostics.truncated,
        'error'
      );
    }

    this.outputChannel.appendLine(`ERROR: Chat request failed: ${errorMessage}`);
    if (errorStack) {
      this.outputChannel.appendLine(`Stack trace: ${errorStack}`);
    }
    this.showOutputChannel();

    const isToolError = errorMessage.includes('HarmonyError') || errorMessage.includes('unexpected tokens');
    const isContextLimitError = errorMessage.includes('context length') || errorMessage.includes('n_ctx:');

    if (isContextLimitError) {
      this.outputChannel.appendLine('HINT: The request exceeded the model runtime context length.');
      this.outputChannel.appendLine('Try reducing pasted context, increasing LM Studio context length, or lowering the configured output token budget.');

      vscode.window.showErrorMessage(
        'GitHub Copilot LLM Gateway: The request exceeded the model context length. Reduce the chat history or raise the LM Studio runtime context length.',
        'Open Output', 'Open Settings'
      ).then((selection: string | undefined) => {
        if (selection === 'Open Output') {
          this.outputChannel.show();
        } else if (selection === 'Open Settings') {
          vscode.commands.executeCommand('workbench.action.openSettings', 'github.copilot.llm-gateway');
        }
      });
    } else if (isToolError) {
      this.outputChannel.appendLine('HINT: This appears to be a tool calling format error.');
      this.outputChannel.appendLine('The model may not support function calling properly.');
      this.outputChannel.appendLine('Try: 1) Using a different model, 2) Disabling tool calling in settings, or 3) Checking inference server logs');

      vscode.window.showErrorMessage(
        `GitHub Copilot LLM Gateway: Model failed to generate valid tool calls. This model may not support function calling. Check Output panel for details.`,
        'Open Output', 'Disable Tool Calling'
      ).then((selection: string | undefined) => {
        if (selection === 'Open Output') {
          this.outputChannel.show();
        } else if (selection === 'Disable Tool Calling') {
          vscode.workspace.getConfiguration('github.copilot.llm-gateway').update('enableToolCalling', false, vscode.ConfigurationTarget.Global);
        }
      });
    } else {
      vscode.window.showErrorMessage(`GitHub Copilot LLM Gateway: Chat request failed. ${errorMessage}`);
    }

    throw error;
  }

  /**
   * Provide language model chat response - streams responses from inference server
   */
  async provideLanguageModelChatResponse(
    model: vscode.LanguageModelChatInformation,
    messages: readonly vscode.LanguageModelChatMessage[],
    options: vscode.ProvideLanguageModelChatResponseOptions,
    progress: vscode.Progress<vscode.LanguageModelResponsePart>,
    token: vscode.CancellationToken
  ): Promise<void> {
    this.showRequestStartDiagnostics(model.id);
    this.outputChannel.appendLine(`Sending chat request to model: ${model.id}`);
    this.outputChannel.appendLine(`Tool mode: ${options.toolMode}, Tools: ${options.tools?.length || 0}`);
    this.outputChannel.appendLine(`Message count: ${messages.length}`);

    this.showWelcomeNotification(model.id);

    // Convert messages
    const openAIMessages: Record<string, unknown>[] = [];
    for (const msg of messages) {
      openAIMessages.push(...this.convertSingleMessageWithLogging(msg));
    }
    this.outputChannel.appendLine(`Converted to ${openAIMessages.length} OpenAI messages`);

    // Log message structure
    for (let i = 0; i < openAIMessages.length; i++) {
      const msg = openAIMessages[i];
      const toolCallId = typeof msg.tool_call_id === 'string' ? msg.tool_call_id : 'none';
      this.outputChannel.appendLine(`  Message ${i + 1}: role=${msg.role}, hasContent=${!!msg.content}, hasToolCalls=${!!msg.tool_calls}, toolCallId=${toolCallId}`);
    }

    // Calculate token limits and truncate
    const modelMaxContext = this.config.defaultMaxTokens || GatewayProvider.DEFAULT_MAX_CONTEXT_TOKENS;
    const desiredOutputTokens = Math.min(this.config.defaultMaxOutputTokens || GatewayProvider.DEFAULT_MAX_OUTPUT_TOKENS, Math.floor(modelMaxContext / 2));
    const toolsTokenEstimate = options.tools ? Math.ceil(JSON.stringify(options.tools).length / 4 * 1.2) : 0;
    const maxInputTokens = modelMaxContext - desiredOutputTokens - toolsTokenEstimate - 256;

    const truncatedMessages = this.truncateMessagesToFit(openAIMessages, maxInputTokens);
    const wasTruncated = truncatedMessages.length < openAIMessages.length;
    if (wasTruncated) {
      this.outputChannel.appendLine(`WARNING: Truncated conversation from ${openAIMessages.length} to ${truncatedMessages.length} messages to fit context limit`);
      this.showOutputChannel();
    }

    // Build input text for token estimation
    const inputText = truncatedMessages
      .map((m) => {
        let text = typeof m.content === 'string' ? m.content : JSON.stringify(m.content || '');
        if (m.tool_calls) { text += JSON.stringify(m.tool_calls); }
        return text;
      })
      .join('\n');

    const toolsOverhead = options.tools ? Math.ceil(JSON.stringify(options.tools).length / 4) : 0;
    const estimatedInputTokens = await this.provideTokenCount(model, inputText, token);
    const safeMaxOutputTokens = this.calculateSafeMaxOutputTokens(estimatedInputTokens, toolsOverhead);

    this.outputChannel.appendLine(
      `Token estimate: input=${estimatedInputTokens}, tools=${toolsOverhead}, model_context=${modelMaxContext}, chosen_max_tokens=${safeMaxOutputTokens}`
    );

    // Build request
    const hasTools = this.config.enableToolCalling && options.tools && options.tools.length > 0;
    const temperature = hasTools ? (this.config.agentTemperature ?? 0) : 0.7;

    const requestOptions: Record<string, unknown> = {
      model: model.id,
      messages: truncatedMessages,
      max_tokens: safeMaxOutputTokens,
      temperature,
    };

    const toolsConfig = this.buildToolsConfig(model, options);
    if (toolsConfig) {
      requestOptions.tools = toolsConfig;
      if (options.toolMode !== undefined) {
        requestOptions.tool_choice = options.toolMode === vscode.LanguageModelChatToolMode.Required ? 'required' : 'auto';
      }
      requestOptions.parallel_tool_calls = this.shouldUseParallelToolCalls(model.id);
      this.outputChannel.appendLine(`Sending ${toolsConfig.length} tools to model (parallel: ${requestOptions.parallel_tool_calls})`);
    }

    if (options.modelOptions) {
      Object.assign(requestOptions, options.modelOptions);
    }

    // Log request
    const debugRequest = JSON.stringify(requestOptions, null, 2);
    this.outputChannel.appendLine(debugRequest.length > 2000 ? `Request (truncated): ${debugRequest.substring(0, 2000)}...` : `Request: ${debugRequest}`);

    try {
      let totalContent = '';
      let totalToolCalls = 0;
      let totalTextParts = 0;
      let hadThinking = false;
      let lastFinishReason: string | undefined;
      const parser = new ThinkingParser();
      let inReasoningField = false;

      for await (const chunk of this.client.streamChatCompletion(requestOptions as unknown as OpenAIChatCompletionRequest, token) as AsyncGenerator<StreamingChatResult, void, unknown>) {
        if (token.isCancellationRequested) { break; }
        if (chunk.finish_reason) {
          lastFinishReason = chunk.finish_reason;
        }

        // reasoning_content field (LM Studio / DeepSeek-R1 structured output)
        if (chunk.reasoning_content) {
          hadThinking = true;
          inReasoningField = true;
          progress.report(new vscode.LanguageModelThinkingPart(chunk.reasoning_content));
        }

        // text content — may contain raw <thinking> tags
        if (chunk.content) {
          if (inReasoningField) {
            inReasoningField = false;
            progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
          }
          totalContent += chunk.content;
          for (const piece of parser.process(chunk.content)) {
            if (piece.t === 'T') {
              hadThinking = true;
              progress.report(new vscode.LanguageModelThinkingPart(piece.c));
            } else if (piece.t === 'E') {
              progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
            } else if (piece.c) {
              totalTextParts++;
              progress.report(new vscode.LanguageModelTextPart(piece.c));
            }
          }
        }

        if (chunk.finished_tool_calls?.length) {
          for (const toolCall of chunk.finished_tool_calls) {
            totalToolCalls++;
            this.processToolCall(toolCall, progress);
          }
        }
      }

      // Flush any remaining buffered content from the parser
      let thinkingForceClosed = false;
      for (const piece of parser.flush()) {
        if (piece.t === 'T') {
          hadThinking = true;
          progress.report(new vscode.LanguageModelThinkingPart(piece.c));
        } else if (piece.t === 'E') {
          thinkingForceClosed = true;
          progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
        } else if (piece.c) {
          totalTextParts++;
          progress.report(new vscode.LanguageModelTextPart(piece.c));
        }
      }

      if (inReasoningField) {
        progress.report(new vscode.LanguageModelThinkingPart('', '', { vscode_reasoning_done: true }));
      }

      // If thinking was force-closed (stream ended inside a think block, e.g. token limit
      // reached during thinking), emit a fallback text part so Copilot Chat shows the response.
      if (thinkingForceClosed && totalTextParts === 0 && totalToolCalls === 0) {
        totalTextParts++;
        progress.report(new vscode.LanguageModelTextPart(
          '*(The model ran out of output tokens while thinking and could not produce a response. ' +
          'Try increasing the context length or max output tokens in LM Studio, ' +
          'or disable thinking for this model.)*'
        ));
      }

      this.outputChannel.appendLine(`Completed chat request, received ${totalContent.length} chars, ${totalTextParts} text parts, ${totalToolCalls} tool calls`);

      if (lastFinishReason === 'length' && totalTextParts === 0 && totalToolCalls === 0 && hadThinking) {
        this.appendRequestSummary(estimatedInputTokens, safeMaxOutputTokens, wasTruncated, lastFinishReason);
        await this.handleReasoningBudgetExhausted(model, inputText, safeMaxOutputTokens, token, progress);
        return;
      }

      if (totalTextParts === 0 && totalToolCalls === 0) {
        const retryResult = await this.retryFinalAnswerOnly(requestOptions, progress, token);
        if (retryResult.totalTextParts > 0) {
          this.appendRequestSummary(estimatedInputTokens, safeMaxOutputTokens, wasTruncated, `retry-recovered:${retryResult.finishReason || 'unknown'}`);
          return;
        }

        this.appendRequestSummary(estimatedInputTokens, safeMaxOutputTokens, wasTruncated, lastFinishReason || 'no-renderable-response');
        await this.handleNoRenderableResponse(
          model,
          inputText,
          safeMaxOutputTokens,
          lastFinishReason,
          hadThinking,
          token,
          progress
        );
        return;
      }

      // Only flag empty response if no content, no tool calls AND no thinking AND no fallback was emitted.
      if (totalContent.length === 0 && totalToolCalls === 0 && !hadThinking && !thinkingForceClosed) {
        this.appendRequestSummary(estimatedInputTokens, safeMaxOutputTokens, wasTruncated, lastFinishReason || 'empty');
        await this.handleEmptyResponse(model, inputText, openAIMessages.length, requestOptions.tools ? (requestOptions.tools as unknown[]).length : 0, token, progress);
      } else if (wasTruncated || lastFinishReason === 'length') {
        this.appendRequestSummary(estimatedInputTokens, safeMaxOutputTokens, wasTruncated, lastFinishReason || 'unknown');
      }
    } catch (error) {
      this.handleChatError(error, {
        estimatedInputTokens,
        chosenMaxTokens: safeMaxOutputTokens,
        truncated: wasTruncated,
      });
    }
  }

  /**
   * Provide token count estimation
   */
  async provideTokenCount(
    model: vscode.LanguageModelChatInformation,
    text: string | vscode.LanguageModelChatMessage,
    token: vscode.CancellationToken
  ): Promise<number> {
    // Simple approximation: ~4 characters per token
    // This is a rough estimate; for more accuracy, could use tiktoken library
    let content: string;

    if (typeof text === 'string') {
      content = text;
    } else {
      // Filter and extract only text parts from the message content
      content = text.content
        .filter((part): part is vscode.LanguageModelTextPart => part instanceof vscode.LanguageModelTextPart)
        .map((part) => part.value)
        .join('');
    }

    const estimatedTokens = Math.ceil(content.length / 4);
    return estimatedTokens;
  }

  /**
   * Show a timed notification with a link to settings (once per session)
   */
  private showWelcomeNotification(modelId: string): void {
    if (this.hasShownWelcomeNotification) {
      return;
    }
    this.hasShownWelcomeNotification = true;

    vscode.window.withProgress(
      {
        location: vscode.ProgressLocation.Notification,
        title: `LLM Gateway: ${modelId}  —  [Settings](command:workbench.action.openSettings?%22github.copilot.llm-gateway%22)`,
        cancellable: false,
      },
      () => new Promise((resolve) => setTimeout(resolve, 3000))
    );
  }

  /**
   * Load configuration from VS Code settings
   */
  private loadConfig(): GatewayConfig {
    const config = vscode.workspace.getConfiguration('github.copilot.llm-gateway');

    const cfg: GatewayConfig = {
      serverUrl: config.get<string>('serverUrl', 'http://127.0.0.1:1234'),
      apiKey: config.get<string>('apiKey', ''),
      requestTimeout: config.get<number>('requestTimeout', GatewayProvider.DEFAULT_REQUEST_TIMEOUT_MS),
      defaultMaxTokens: config.get<number>('defaultMaxTokens', GatewayProvider.DEFAULT_MAX_CONTEXT_TOKENS),
      defaultMaxOutputTokens: config.get<number>('defaultMaxOutputTokens', GatewayProvider.DEFAULT_MAX_OUTPUT_TOKENS),
      enableToolCalling: config.get<boolean>('enableToolCalling', true),
      parallelToolCalling: config.get<boolean>('parallelToolCalling', true),
      agentTemperature: config.get<number>('agentTemperature', 0),
    };

    // Validate requestTimeout
    if (cfg.requestTimeout <= 0) {
      this.outputChannel.appendLine(`ERROR: requestTimeout must be > 0; using default ${GatewayProvider.DEFAULT_REQUEST_TIMEOUT_MS}`);
      cfg.requestTimeout = GatewayProvider.DEFAULT_REQUEST_TIMEOUT_MS;
    }

    // Validate serverUrl format
    try {
      new URL(cfg.serverUrl);
    } catch {
      this.outputChannel.appendLine(`ERROR: Invalid server URL: ${cfg.serverUrl}`);
      throw new Error(`Invalid server URL: ${cfg.serverUrl}`);
    }

    // Validate defaultMaxOutputTokens relative to defaultMaxTokens
    if (cfg.defaultMaxOutputTokens >= cfg.defaultMaxTokens) {
      const adjusted = Math.max(64, cfg.defaultMaxTokens - 256);
      this.outputChannel.appendLine(
        `WARNING: github.copilot.llm-gateway.defaultMaxOutputTokens (${cfg.defaultMaxOutputTokens}) >= defaultMaxTokens (${cfg.defaultMaxTokens}). Adjusting to ${adjusted}.`
      );
      vscode.window.showWarningMessage(
        `GitHub Copilot LLM Gateway: 'defaultMaxOutputTokens' was >= 'defaultMaxTokens'. Adjusted to ${adjusted} to avoid request errors.`
      );
      cfg.defaultMaxOutputTokens = adjusted;
    }

    return cfg;
  }

  /**
   * Reload configuration and update client
   */
  private reloadConfig(): void {
    this.config = this.loadConfig();
    this.client.updateConfig(this.config);
    this.outputChannel.appendLine('Configuration reloaded');
  }
}
