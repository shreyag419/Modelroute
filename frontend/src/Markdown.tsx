import ReactMarkdown from "react-markdown";
import highlight from "rehype-highlight";
import "highlight.js/styles/github-dark.css";

export default function Markdown({ text }: { text: string }) {
  return (
    <ReactMarkdown
      skipHtml
      rehypePlugins={[highlight]}
      disallowedElements={["img", "a"]}
      unwrapDisallowed
    >
      {text}
    </ReactMarkdown>
  );
}
