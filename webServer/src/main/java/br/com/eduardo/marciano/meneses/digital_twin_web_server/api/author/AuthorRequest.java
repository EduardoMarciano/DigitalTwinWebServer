package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

public record AuthorRequest(
        Long id,
		String name,
		String email) {
}
