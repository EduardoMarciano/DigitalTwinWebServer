package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import org.springframework.stereotype.Component;

@Component
public class AuthorConverter {

	public AuthorResponse toDTO(Author author) {
		if (author == null) {
			return null;
		}
		return new AuthorResponse(
				author.getId(),
				author.getName(),
				author.getEmail(),
				author.getCreatedAt(),
				author.getUpdatedAt());
	}

	public Author toEntity(AuthorRequest request) {
		if (request == null) {
			return null;
		}
		return new Author(request.id(), request.name(), request.email());
	}
}
